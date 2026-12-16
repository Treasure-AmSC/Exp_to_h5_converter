"""Converter for raw FCC EDM4hep ROOT files to Treasure HDF5 format.

Populates the Treasure `common/` schema (electrons, muons, photons, jets,
tracks, met, event) and stores lossless flattened `fcc/` collections for
ReconstructedParticles (PFOs), TrackerHits, and CalorimeterHits indexed by
per-event offsets for hit-level or PFO-level tokenization.
"""

import argparse
import json
import h5py
import numpy as np
import uproot
import awkward as ak

C_LIGHT_GEV_MM_T = 0.000299792458  # pT [GeV] = c * Bz [T] / |omega [1/mm]|


def wrap_phi(phi):
    return ((phi + np.pi) % (2.0 * np.pi)) - np.pi


def cartesian_to_cylindrical(px, py, pz):
    pt = np.sqrt(px**2 + py**2)
    p = np.sqrt(pt**2 + pz**2)
    eta = np.arcsinh(pz / np.maximum(pt, 1e-7))
    phi = wrap_phi(np.arctan2(py, px))
    theta = np.arccos(np.minimum(np.maximum(pz / np.maximum(p, 1e-7), -1.0), 1.0))
    return pt, eta, phi, p, theta


class FCCEDM4hepConverter:
    def __init__(self, input_file, tree_name="events", max_objects=20, max_tracks=50, experiment_id=2):
        self.input_file = input_file
        self.tree_name = tree_name
        self.max_objects = max_objects
        self.max_tracks = max_tracks
        self.experiment_id = experiment_id

    def _pad(self, ak_arr, max_len, dtype=np.float32, fill_value=0.0):
        padded = ak.pad_none(ak_arr, max_len, axis=1, clip=True)
        return ak.to_numpy(ak.fill_none(padded, fill_value)).astype(dtype)

    def _build_collection_from_indices(self, rp, indices, include_charge=True):
        """Slices ReconstructedParticles by Podio relation indices, sorts by pT, and pads."""
        px = rp["ReconstructedParticles.momentum.x"][indices]
        py = rp["ReconstructedParticles.momentum.y"][indices]
        pz = rp["ReconstructedParticles.momentum.z"][indices]
        pt, eta, phi, _, _ = cartesian_to_cylindrical(px, py, pz)

        sort_idx = ak.argsort(pt, axis=1, ascending=False)
        counts_total = ak.to_numpy(ak.num(pt, axis=1)).astype(np.int32)
        mask = np.arange(self.max_objects)[None, :] < np.minimum(counts_total, self.max_objects)[:, None]

        out = {
            "pt": self._pad(pt[sort_idx], self.max_objects),
            "eta": self._pad(eta[sort_idx], self.max_objects),
            "phi": self._pad(phi[sort_idx], self.max_objects),
            "trk_iso03": np.zeros((len(pt), self.max_objects), dtype=np.float32),
            "mask": mask,
            "n": mask.sum(axis=1).astype(np.int32),
        }
        if include_charge:
            charge = rp["ReconstructedParticles.charge"][indices]
            out["charge"] = self._pad(charge[sort_idx], self.max_objects)

        pfo_idx = self._pad(indices[sort_idx], self.max_objects, dtype=np.int32, fill_value=-1)
        return out, pfo_idx

    def _flatten_with_offsets(self, cols_dict, feature_names):
        """Flattens jagged per-event branches into [total_items, N_feat] + [n_events + 1] offsets."""
        counts = ak.to_numpy(ak.num(cols_dict[feature_names[0]], axis=1)).astype(np.int64)
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        flat = np.stack(
            [ak.to_numpy(ak.flatten(cols_dict[f])).astype(np.float32) for f in feature_names],
            axis=1,
        )
        return flat, offsets

    def convert(self, output_file, include_tracker_hits=True, include_calo_hits=True, include_pfos=True):
        with uproot.open(f"{self.input_file}:{self.tree_name}") as tree:
            available = set(tree.keys(recursive=True))

            # Detect TrackerHits energy branch capitalization across EDM4hep versions
            trk_keys = set(tree["TrackerHits"].keys()) if "TrackerHits" in tree else set()
            trk_hit_e_branch = next(
                (k for k in ("TrackerHits.eDep", "TrackerHits.edep", "TrackerHits.EDep") if k in trk_keys),
                None,
            )
            if include_tracker_hits and trk_hit_e_branch is None:
                raise KeyError(f"Could not find TrackerHits energy branch in: {sorted(trk_keys)}")

            branches = [
                # ReconstructedParticles & lepton/photon relation indices
                "ReconstructedParticles.momentum.x", "ReconstructedParticles.momentum.y",
                "ReconstructedParticles.momentum.z", "ReconstructedParticles.energy",
                "ReconstructedParticles.mass", "ReconstructedParticles.charge",
                "ReconstructedParticles.type",
                "Electron#0.index", "Muon#0.index", "Photon#0.index",
                # Jets & MET
                "Jet.momentum.x", "Jet.momentum.y", "Jet.momentum.z",
                "Jet.energy", "Jet.mass",
                "Jet.particles_begin", "Jet.particles_end", "Jet#2.index",
                "MissingET.momentum.x", "MissingET.momentum.y", "MissingET.energy",
                # Tracks & B-field
                "magFieldBz",
                "EFlowTrack.trackStates_begin",
                "EFlowTrack_1.D0", "EFlowTrack_1.Z0", "EFlowTrack_1.phi",
                "EFlowTrack_1.tanLambda", "EFlowTrack_1.omega",
            ]

            if include_tracker_hits:
                branches += [
                    "TrackerHits.position.x", "TrackerHits.position.y", "TrackerHits.position.z",
                    trk_hit_e_branch, "TrackerHits.time", "TrackerHits.cellID",
                ]
            if include_calo_hits:
                branches += [
                    "CalorimeterHits.position.x", "CalorimeterHits.position.y", "CalorimeterHits.position.z",
                    "CalorimeterHits.energy", "CalorimeterHits.time", "CalorimeterHits.cellID",
                ]

            arrays = tree.arrays(branches, library="ak")

        n_events = len(arrays)

        # --- 1. common/event ---
        common_event = {
            "experiment_id": np.full(n_events, self.experiment_id, dtype=np.int8),
            "is_simulation": np.ones(n_events, dtype=np.int8),
            "mu": np.zeros(n_events, dtype=np.float32),
            "pvx": np.zeros(n_events, dtype=np.float32),
            "pvy": np.zeros(n_events, dtype=np.float32),
            "pvz": np.zeros(n_events, dtype=np.float32),
        }

        # --- 2. common/{electrons, muons, photons, taus} ---
        common_electrons, el_pfo_idx = self._build_collection_from_indices(
            arrays, arrays["Electron#0.index"], include_charge=True
        )
        common_muons, mu_pfo_idx = self._build_collection_from_indices(
            arrays, arrays["Muon#0.index"], include_charge=True
        )
        common_photons, ph_pfo_idx = self._build_collection_from_indices(
            arrays, arrays["Photon#0.index"], include_charge=False
        )
        common_taus = {
            "pt": np.zeros((n_events, self.max_objects), dtype=np.float32),
            "eta": np.zeros((n_events, self.max_objects), dtype=np.float32),
            "phi": np.zeros((n_events, self.max_objects), dtype=np.float32),
            "charge": np.zeros((n_events, self.max_objects), dtype=np.float32),
            "mask": np.zeros((n_events, self.max_objects), dtype=bool),
            "n": np.zeros(n_events, dtype=np.int32),
        }

        # --- 3. common/jets & fcc/jets ---
        j_pt, j_eta, j_phi, j_p, j_theta = cartesian_to_cylindrical(
            arrays["Jet.momentum.x"], arrays["Jet.momentum.y"], arrays["Jet.momentum.z"]
        )
        j_sort = ak.argsort(j_pt, axis=1, ascending=False)
        j_counts = ak.to_numpy(ak.num(j_pt, axis=1)).astype(np.int32)
        j_mask = np.arange(self.max_objects)[None, :] < np.minimum(j_counts, self.max_objects)[:, None]

        # Extract per-jet constituent PFO indices (Jet -> Jet#2.index) in pT-sorted jet order
        pfo_is_charged = arrays["ReconstructedParticles.charge"] != 0
        jet_idx_flat = arrays["Jet#2.index"]
        j_starts = arrays["Jet.particles_begin"]
        j_ends = arrays["Jet.particles_end"]

        j_n_trk_list = []
        sorted_j_sort = ak.to_list(j_sort)
        flat_constituent_pfo_idx = []
        counts_2d = np.zeros((n_events, self.max_objects), dtype=np.int64)

        for ev_i, (ev_c, ev_idx, ev_s, ev_e, ev_order) in enumerate(
            zip(pfo_is_charged, jet_idx_flat, j_starts, j_ends, sorted_j_sort)
        ):
            ev_s_list = ak.to_list(ev_s)
            ev_e_list = ak.to_list(ev_e)
            # Count charged tracks for all jets before padding
            j_n_trk_list.append(
                [int(ak.sum(ev_c[ev_idx[s:e]])) for s, e in zip(ev_s_list, ev_e_list)]
            )
            # Store constituent PFO indices in pT-sorted order up to max_objects
            for slot, orig_j in enumerate(ev_order[: self.max_objects]):
                c_indices = ak.to_numpy(ev_idx[ev_s_list[orig_j] : ev_e_list[orig_j]]).astype(np.int32)
                flat_constituent_pfo_idx.append(c_indices)
                counts_2d[ev_i, slot] = len(c_indices)

        j_n_trk = ak.Array(j_n_trk_list)
        constituent_pfo_idx = (
            np.concatenate(flat_constituent_pfo_idx)
            if flat_constituent_pfo_idx
            else np.empty(0, dtype=np.int32)
        )

        ends_2d = np.cumsum(counts_2d.reshape(-1)).reshape(n_events, self.max_objects)
        jet_const_offsets = np.zeros((n_events, self.max_objects + 1), dtype=np.int64)
        jet_const_offsets[:, 1:] = ends_2d
        if n_events > 1:
            jet_const_offsets[1:, 0] = ends_2d[:-1, -1]

        common_jets = {
            "pt": self._pad(j_pt[j_sort], self.max_objects),
            "eta": self._pad(j_eta[j_sort], self.max_objects),
            "phi": self._pad(j_phi[j_sort], self.max_objects),
            "mass": self._pad(arrays["Jet.mass"][j_sort], self.max_objects),
            "n_trk": self._pad(j_n_trk[j_sort], self.max_objects),
            "mask": j_mask,
            "n": j_mask.sum(axis=1).astype(np.int32),
        }
        fcc_jets = {
            "p": self._pad(j_p[j_sort], self.max_objects),
            "theta": self._pad(j_theta[j_sort], self.max_objects),
            "e": self._pad(arrays["Jet.energy"][j_sort], self.max_objects),
            "constituent_pfo_idx": constituent_pfo_idx,
            "constituent_offsets": jet_const_offsets,
        }

        # --- 4. common/met ---
        met_px = ak.to_numpy(ak.fill_none(ak.firsts(arrays["MissingET.momentum.x"]), 0.0)).astype(np.float32)
        met_py = ak.to_numpy(ak.fill_none(ak.firsts(arrays["MissingET.momentum.y"]), 0.0)).astype(np.float32)
        met_sumet = ak.to_numpy(ak.fill_none(ak.firsts(arrays["MissingET.energy"]), 0.0)).astype(np.float32)
        common_met = {
            "pt": np.sqrt(met_px**2 + met_py**2).astype(np.float32),
            "phi": wrap_phi(np.arctan2(met_py, met_px)).astype(np.float32),
            "sumet": met_sumet,
        }

        # --- 5. common/tracks (from EFlowTrack -> EFlowTrack_1 IP TrackState) ---
        ts_idx = arrays["EFlowTrack.trackStates_begin"]
        bz = ak.fill_none(ak.firsts(arrays["magFieldBz"]), 2.0)  # fallback 2.0 T (IDEA)
        omega = arrays["EFlowTrack_1.omega"][ts_idx]
        trk_pt = C_LIGHT_GEV_MM_T * np.abs(bz) / np.maximum(np.abs(omega), 1e-9)
        trk_eta = np.arcsinh(arrays["EFlowTrack_1.tanLambda"][ts_idx])
        trk_phi = wrap_phi(arrays["EFlowTrack_1.phi"][ts_idx])
        trk_d0 = arrays["EFlowTrack_1.D0"][ts_idx]
        trk_z0 = arrays["EFlowTrack_1.Z0"][ts_idx]

        t_sort = ak.argsort(trk_pt, axis=1, ascending=False)
        t_counts_total = ak.to_numpy(ak.num(trk_pt, axis=1)).astype(np.int32)
        t_mask = np.arange(self.max_tracks)[None, :] < np.minimum(t_counts_total, self.max_tracks)[:, None]

        common_tracks = {
            "pt": self._pad(trk_pt[t_sort], self.max_tracks),
            "eta": self._pad(trk_eta[t_sort], self.max_tracks),
            "phi": self._pad(trk_phi[t_sort], self.max_tracks),
            "d0": self._pad(trk_d0[t_sort], self.max_tracks),
            "z0": self._pad(trk_z0[t_sort], self.max_tracks),
            "mask": t_mask,
            "n": t_mask.sum(axis=1).astype(np.int32),
            "n_total": t_counts_total,
        }

        # --- 6. Flattened hit & PFO collections for tokenizers ---
        fcc_groups = {
            "jets": fcc_jets,
            "electrons": {"pfo_idx": el_pfo_idx},
            "muons": {"pfo_idx": mu_pfo_idx},
            "photons": {"pfo_idx": ph_pfo_idx},
        }
        feature_meta = {}

        if include_pfos:
            pfo_names = ["px", "py", "pz", "e", "mass", "charge", "type"]
            pfo_cols = {
                "px": arrays["ReconstructedParticles.momentum.x"],
                "py": arrays["ReconstructedParticles.momentum.y"],
                "pz": arrays["ReconstructedParticles.momentum.z"],
                "e": arrays["ReconstructedParticles.energy"],
                "mass": arrays["ReconstructedParticles.mass"],
                "charge": arrays["ReconstructedParticles.charge"],
                "type": arrays["ReconstructedParticles.type"],
            }
            pfo_feat, pfo_off = self._flatten_with_offsets(pfo_cols, pfo_names)
            fcc_groups["pfo"] = {"features": pfo_feat, "offsets": pfo_off}
            feature_meta["pfo_feature_names"] = json.dumps(pfo_names)

        if include_tracker_hits:
            th_names = ["x", "y", "z", "eDep", "time"]
            th_cols = {
                "x": arrays["TrackerHits.position.x"],
                "y": arrays["TrackerHits.position.y"],
                "z": arrays["TrackerHits.position.z"],
                "eDep": arrays[trk_hit_e_branch],
                "time": arrays["TrackerHits.time"],
            }
            th_feat, th_off = self._flatten_with_offsets(th_cols, th_names)
            th_cell_id = ak.to_numpy(ak.flatten(arrays["TrackerHits.cellID"])).astype(np.uint64)
            fcc_groups["tracker_hits"] = {
                "features": th_feat,
                "cellID": th_cell_id,
                "offsets": th_off,
            }
            feature_meta["tracker_hit_feature_names"] = json.dumps(th_names)

        if include_calo_hits:
            ch_names = ["x", "y", "z", "energy", "time"]
            ch_cols = {
                "x": arrays["CalorimeterHits.position.x"],
                "y": arrays["CalorimeterHits.position.y"],
                "z": arrays["CalorimeterHits.position.z"],
                "energy": arrays["CalorimeterHits.energy"],
                "time": arrays["CalorimeterHits.time"],
            }
            ch_feat, ch_off = self._flatten_with_offsets(ch_cols, ch_names)
            ch_cell_id = ak.to_numpy(ak.flatten(arrays["CalorimeterHits.cellID"])).astype(np.uint64)
            fcc_groups["calo_hits"] = {
                "features": ch_feat,
                "cellID": ch_cell_id,
                "offsets": ch_off,
            }
            feature_meta["calo_hit_feature_names"] = json.dumps(ch_names)

        # --- 7. Write HDF5 ---
        comp = {"compression": "gzip", "compression_opts": 4}
        common_all = {
            "event": common_event,
            "electrons": common_electrons,
            "muons": common_muons,
            "photons": common_photons,
            "taus": common_taus,
            "jets": common_jets,
            "tracks": common_tracks,
            "met": common_met,
        }

        with h5py.File(output_file, "w") as f:
            f.attrs["sample_label"] = "simulation"

            common_grp = f.create_group("common")
            for sub, data_dict in common_all.items():
                g = common_grp.create_group(sub)
                for k, v in data_dict.items():
                    g.create_dataset(k, data=v, **comp)

            fcc_grp = f.create_group("fcc")
            for sub, data_dict in fcc_groups.items():
                g = fcc_grp.create_group(sub)
                for k, v in data_dict.items():
                    g.create_dataset(k, data=v, **comp)

            meta = f.create_group("metadata")
            meta.attrs["experiment"] = "FCC"
            meta.attrs["experiment_id"] = np.int64(self.experiment_id)
            meta.attrs["data_format"] = "EDM4hep"
            meta.attrs["is_mc"] = np.True_
            meta.attrs["n_events"] = np.int64(n_events)
            meta.attrs["max_objects"] = np.int64(self.max_objects)
            meta.attrs["max_tracks"] = np.int64(self.max_tracks)
            meta.attrs["input_file"] = self.input_file
            meta.attrs["units_pt"] = "GeV"
            meta.attrs["units_p"] = "GeV"
            meta.attrs["units_energy"] = "GeV"
            meta.attrs["units_angles"] = "radians"
            meta.attrs["units_d0_z0"] = "mm"
            meta.attrs["units_position"] = "mm"
            for k, v in feature_meta.items():
                meta.attrs[k] = v

            schema = {
                "common": {sub: list(d.keys()) for sub, d in common_all.items()},
                "fcc": {sub: list(d.keys()) for sub, d in fcc_groups.items()},
            }
            meta.attrs["schema_json"] = json.dumps(schema)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert FCC EDM4hep ROOT file to Treasure HDF5")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-t", "--tree", default="events")
    parser.add_argument("--no_tracker_hits", action="store_true")
    parser.add_argument("--no_calo_hits", action="store_true")
    parser.add_argument("--no_pfos", action="store_true")
    args = parser.parse_args()

    FCCEDM4hepConverter(args.input, tree_name=args.tree).convert(
        args.output,
        include_tracker_hits=not args.no_tracker_hits,
        include_calo_hits=not args.no_calo_hits,
        include_pfos=not args.no_pfos,
    )
