"""Converter for FCC stage-1 event-level ROOT ntuples to Treasure HDF5 format.

Each entry in the input `events` TTree corresponds to a single collision event
with variable jet multiplicity (`event_njet`) and particle-flow constituents
(`pfcand_*`).
"""

import argparse
import json
import h5py
import numpy as np
import uproot
import awkward as ak

PFCAND_FEATURES = [
    "pfcand_erel_log", "pfcand_thetarel", "pfcand_phirel",
    "pfcand_dptdpt", "pfcand_detadeta", "pfcand_dphidphi",
    "pfcand_dxydxy", "pfcand_dzdz", "pfcand_dxydz",
    "pfcand_dphidxy", "pfcand_dlambdadz", "pfcand_dxyc",
    "pfcand_dxyctgtheta", "pfcand_phic", "pfcand_phidz",
    "pfcand_phictgtheta", "pfcand_cdz", "pfcand_cctgtheta",
    "pfcand_mtof", "pfcand_dndx", "pfcand_charge",
    "pfcand_isMu", "pfcand_isEl", "pfcand_isChargedHad",
    "pfcand_isGamma", "pfcand_isNeutralHad", "pfcand_type",
    "pfcand_dxy", "pfcand_dz",
    "pfcand_btagSip2dVal", "pfcand_btagSip2dSig",
    "pfcand_btagSip3dVal", "pfcand_btagSip3dSig",
    "pfcand_btagJetDistVal", "pfcand_btagJetDistSig",
    "pfcand_e", "pfcand_p", "pfcand_theta", "pfcand_phi",
]


def theta_to_eta(theta):
    theta_clipped = np.minimum(np.maximum(theta, 1e-7), np.pi - 1e-7)
    return -np.log(np.tan(theta_clipped / 2.0))


def wrap_phi(phi):
    return ((phi + np.pi) % (2.0 * np.pi)) - np.pi


class FCCEventConverter:
    def __init__(self, input_file, tree_name="events", max_objects=20, max_tracks=50, experiment_id=2):
        self.input_file = input_file
        self.tree_name = tree_name
        self.max_objects = max_objects
        self.max_tracks = max_tracks
        self.experiment_id = experiment_id

    def _pad_jagged(self, ak_arr, max_len, dtype=np.float32, fill_value=0.0):
        padded = ak.pad_none(ak_arr, max_len, axis=1, clip=True)
        return ak.to_numpy(ak.fill_none(padded, fill_value)).astype(dtype)

    def convert(self, output_file, pad_missing_common=False):
        event_branches = ["event_invariant_mass", "event_njet"]
        jet_branches = [
            "jet_p", "jet_e", "jet_mass", "jet_phi", "jet_theta",
            "jet_nconst", "jet_nmu", "jet_nel", "jet_nchad",
            "jet_ngamma", "jet_nnhad",
        ]

        with uproot.open(f"{self.input_file}:{self.tree_name}") as tree:
            arrays = tree.arrays(event_branches + jet_branches + PFCAND_FEATURES, library="ak")

        n_events = len(arrays)

        # --- 1. common/event & fcc/event ---
        common_event = {
            "experiment_id": np.full(n_events, self.experiment_id, dtype=np.int8),
            "is_simulation": np.ones(n_events, dtype=np.int8),
            "mu": np.zeros(n_events, dtype=np.float32),
            "pvx": np.zeros(n_events, dtype=np.float32),
            "pvy": np.zeros(n_events, dtype=np.float32),
            "pvz": np.zeros(n_events, dtype=np.float32),
        }
        fcc_event = {
            "invariant_mass": ak.to_numpy(arrays["event_invariant_mass"]).astype(np.float32),
        }

        # --- 2. common/jets & fcc/jets kinematics ---
        jet_p = arrays["jet_p"]
        jet_theta = arrays["jet_theta"]
        jet_pt = jet_p * np.sin(jet_theta)
        jet_eta = theta_to_eta(jet_theta)
        jet_phi = wrap_phi(ak.values_astype(arrays["jet_phi"], np.float64))
        jet_mass = arrays["jet_mass"]
        jet_e = arrays["jet_e"]
        jet_n_trk = arrays["jet_nchad"] + arrays["jet_nel"] + arrays["jet_nmu"]

        jet_counts_total = ak.to_numpy(ak.num(jet_p, axis=1)).astype(np.int32)
        jet_mask = np.arange(self.max_objects)[None, :] < np.minimum(jet_counts_total, self.max_objects)[:, None]
        jet_n_stored = jet_mask.sum(axis=1).astype(np.int32)

        # Verify event_njet matches len(jet_p) per event
        event_njet = ak.to_numpy(arrays["event_njet"]).astype(np.int32)
        if not np.array_equal(jet_counts_total, event_njet):
            raise ValueError("Mismatch between event_njet and len(jet_p) in at least one event.")

        common_jets = {
            "pt": self._pad_jagged(jet_pt, self.max_objects, np.float32),
            "eta": self._pad_jagged(jet_eta, self.max_objects, np.float32),
            "phi": self._pad_jagged(jet_phi, self.max_objects, np.float32),
            "mass": self._pad_jagged(jet_mass, self.max_objects, np.float32),
            "n_trk": self._pad_jagged(jet_n_trk, self.max_objects, np.float32),
            "mask": jet_mask,
            "n": jet_n_stored,
        }

        fcc_p = self._pad_jagged(jet_p, self.max_objects, np.float32)
        fcc_theta = self._pad_jagged(jet_theta, self.max_objects, np.float32)
        fcc_e = self._pad_jagged(jet_e, self.max_objects, np.float32)

        # --- 3. Constituents: handle both doubly-jagged [evt, jet, const] and flat [evt, const] ---
        if np.any(jet_counts_total > self.max_objects):
            raise ValueError(
                f"Event has {int(jet_counts_total.max())} jets (> max_objects={self.max_objects}); "
                f"increase --max_objects to avoid dropping jets or misaligning constituent offsets."
            )

        is_doubly_jagged = arrays["pfcand_e"].ndim == 3

        if is_doubly_jagged:
            n_const_per_jet = ak.num(arrays["pfcand_e"], axis=2)
            for feat in PFCAND_FEATURES:
                if not ak.all(ak.num(arrays[feat], axis=1) == jet_counts_total):
                    raise ValueError(f"Branch '{feat}' jet count does not match event_njet.")
                if not ak.all(ak.num(arrays[feat], axis=2) == n_const_per_jet):
                    raise ValueError(f"Branch '{feat}' constituent count per jet does not match 'pfcand_e'.")

            counts_2d = self._pad_jagged(n_const_per_jet, self.max_objects, np.int64, fill_value=0)
            pfcand_event = {f: ak.flatten(arrays[f], axis=2) for f in PFCAND_FEATURES}
        else:
            const_per_evt = ak.to_numpy(ak.num(arrays["pfcand_e"], axis=1)).astype(np.int64)
            for feat in PFCAND_FEATURES:
                if not np.array_equal(ak.to_numpy(ak.num(arrays[feat], axis=1)), const_per_evt):
                    raise ValueError(f"Branch '{feat}' constituent count per event does not match 'pfcand_e'.")

            counts_2d = self._pad_jagged(arrays["jet_nconst"], self.max_objects, np.int64, fill_value=0)
            pfcand_event = {f: arrays[f] for f in PFCAND_FEATURES}

            if not np.array_equal(counts_2d.sum(axis=1), const_per_evt):
                raise ValueError("Mismatch between sum(jet_nconst) and len(pfcand_e) in at least one event.")

        # Build constituent_offsets of shape [n_events, max_objects + 1]
        ends_2d = np.cumsum(counts_2d.reshape(-1)).reshape(n_events, self.max_objects)
        constituent_offsets = np.zeros((n_events, self.max_objects + 1), dtype=np.int64)
        constituent_offsets[:, 1:] = ends_2d
        if n_events > 1:
            constituent_offsets[1:, 0] = ends_2d[:-1, -1]

        # Flatten all constituents to [total_constituents, N_feat]
        flat_features = np.stack(
            [ak.to_numpy(ak.flatten(pfcand_event[f])).astype(np.float32) for f in PFCAND_FEATURES],
            axis=1,
        )

        # --- 4. common/tracks (charged PF candidates, sorted by descending pT) ---
        is_charged = pfcand_event["pfcand_charge"] != 0
        trk_p = pfcand_event["pfcand_p"][is_charged]
        trk_theta = pfcand_event["pfcand_theta"][is_charged]
        trk_pt = trk_p * np.sin(trk_theta)
        trk_eta = theta_to_eta(trk_theta)
        trk_phi = wrap_phi(ak.values_astype(pfcand_event["pfcand_phi"][is_charged], np.float64))
        trk_d0 = pfcand_event["pfcand_dxy"][is_charged]
        trk_z0 = pfcand_event["pfcand_dz"][is_charged]

        sort_idx = ak.argsort(trk_pt, axis=1, ascending=False)

        def sort_and_pad_tracks(arr):
            return self._pad_jagged(arr[sort_idx], self.max_tracks, np.float32)

        trk_counts_total = ak.to_numpy(ak.num(trk_pt, axis=1)).astype(np.int32)
        trk_mask = np.arange(self.max_tracks)[None, :] < np.minimum(trk_counts_total, self.max_tracks)[:, None]
        trk_n_stored = trk_mask.sum(axis=1).astype(np.int32)

        common_tracks = {
            "pt": sort_and_pad_tracks(trk_pt),
            "eta": sort_and_pad_tracks(trk_eta),
            "phi": sort_and_pad_tracks(trk_phi),
            "d0": sort_and_pad_tracks(trk_d0),
            "z0": sort_and_pad_tracks(trk_z0),
            "mask": trk_mask,
            "n": trk_n_stored,
            "n_total": trk_counts_total,
        }

        # --- 5. Write HDF5 ---
        comp = {"compression": "gzip", "compression_opts": 4}
        with h5py.File(output_file, "w") as f:
            f.attrs["sample_label"] = "simulation"

            common_grp = f.create_group("common")
            for sub, data_dict in [("event", common_event), ("jets", common_jets), ("tracks", common_tracks)]:
                g = common_grp.create_group(sub)
                for k, v in data_dict.items():
                    g.create_dataset(k, data=v, **comp)

            if pad_missing_common:
                for obj_name, fields in [
                    ("electrons", ["pt", "eta", "phi", "charge", "trk_iso03"]),
                    ("muons", ["pt", "eta", "phi", "charge", "trk_iso03"]),
                    ("taus", ["pt", "eta", "phi", "charge"]),
                    ("photons", ["pt", "eta", "phi", "trk_iso03"]),
                ]:
                    g = common_grp.create_group(obj_name)
                    for fld in fields:
                        g.create_dataset(fld, data=np.zeros((n_events, self.max_objects), dtype=np.float32), **comp)
                    g.create_dataset("mask", data=np.zeros((n_events, self.max_objects), dtype=bool), **comp)
                    g.create_dataset("n", data=np.zeros(n_events, dtype=np.int32), **comp)
                met_g = common_grp.create_group("met")
                for fld in ["pt", "phi", "sumet"]:
                    met_g.create_dataset(fld, data=np.zeros(n_events, dtype=np.float32), **comp)

            fcc_grp = f.create_group("fcc")
            fcc_evt_grp = fcc_grp.create_group("event")
            for k, v in fcc_event.items():
                fcc_evt_grp.create_dataset(k, data=v, **comp)

            fcc_jets = fcc_grp.create_group("jets")
            fcc_jets.create_dataset("p", data=fcc_p, **comp)
            fcc_jets.create_dataset("theta", data=fcc_theta, **comp)
            fcc_jets.create_dataset("e", data=fcc_e, **comp)
            fcc_jets.create_dataset("constituent_offsets", data=constituent_offsets, **comp)

            fcc_const = fcc_grp.create_group("constituents")
            fcc_const.create_dataset("features", data=flat_features, **comp)

            meta = f.create_group("metadata")
            meta.attrs["experiment"] = "FCC"
            meta.attrs["experiment_id"] = np.int64(self.experiment_id)
            meta.attrs["data_format"] = "FCCAnalyses_stage1"
            meta.attrs["is_mc"] = np.True_
            meta.attrs["n_events"] = np.int64(n_events)
            meta.attrs["max_objects"] = np.int64(self.max_objects)
            meta.attrs["max_tracks"] = np.int64(self.max_tracks)
            meta.attrs["input_file"] = self.input_file
            meta.attrs["units_p"] = "GeV"
            meta.attrs["units_pt"] = "GeV"
            meta.attrs["units_energy"] = "GeV"
            meta.attrs["units_angles"] = "radians"
            meta.attrs["units_d0_z0"] = "mm"
            meta.attrs["constituent_feature_names"] = json.dumps(PFCAND_FEATURES)

            common_schema = {
                "event": list(common_event.keys()),
                "jets": list(common_jets.keys()),
                "tracks": list(common_tracks.keys()),
            }

            if pad_missing_common:
                for obj_name, fields in [
                    ("electrons", ["pt", "eta", "phi", "charge", "trk_iso03"]),
                    ("muons", ["pt", "eta", "phi", "charge", "trk_iso03"]),
                    ("taus", ["pt", "eta", "phi", "charge"]),
                    ("photons", ["pt", "eta", "phi", "trk_iso03"]),
                ]:
                    g = common_grp.create_group(obj_name)
                    for fld in fields:
                        g.create_dataset(fld, data=np.zeros((n_events, self.max_objects), dtype=np.float32), **comp)
                    g.create_dataset("mask", data=np.zeros((n_events, self.max_objects), dtype=bool), **comp)
                    g.create_dataset("n", data=np.zeros(n_events, dtype=np.int32), **comp)
                    common_schema[obj_name] = fields + ["mask", "n"]

                met_fields = ["pt", "phi", "sumet"]
                met_g = common_grp.create_group("met")
                for fld in met_fields:
                    met_g.create_dataset(fld, data=np.zeros(n_events, dtype=np.float32), **comp)
                common_schema["met"] = met_fields

            schema = {
                "common": common_schema,
                "fcc": {
                    "event": list(fcc_event.keys()),
                    "jets": ["p", "theta", "e", "constituent_offsets"],
                    "constituents": ["features"],
                },
            }
            meta.attrs["schema_json"] = json.dumps(schema)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert FCC stage-1 event-level ROOT ntuple to Treasure HDF5")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-t", "--tree", default="events")
    parser.add_argument("--max_objects", type=int, default=20)
    parser.add_argument("--max_tracks", type=int, default=50)
    parser.add_argument("--pad_missing_common", action="store_true",
                        help="Create zeroed/masked common/{electrons,muons,taus,photons,met} groups")
    args = parser.parse_args()

    FCCEventConverter(
        args.input,
        tree_name=args.tree,
        max_objects=args.max_objects,
        max_tracks=args.max_tracks,
    ).convert(args.output, pad_missing_common=args.pad_missing_common)
