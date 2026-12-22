#!/usr/bin/env python3
"""
Belle II ntuple → HDF5 Converter  (v1.0 — cross-experiment edition)
====================================================================

Converts Belle II ntuples to HDF5 for the TREASURE foundation model pipeline.

HDF5 Layout
-----------
  /common/    — Cross-experiment variables. All energies/momenta in GeV,
                decay lengths in mm, angles in radians.
  /belle2/    — Belle II-specific variables absent from the contract:
                CMS-frame kinematics, ID and quality variables (basf2-
                native; lengths in cm).
  /truth/     — MC truth matched to the reconstruction slots (PDG lineage).
                Only present for simulation. Never read by the tokenizer.
  /metadata   — HDF5 group attributes: converter version + changelog,
                experiment, inputs, run type, slot budgets, sample
                provenance, generated schema manifest.

Schema
------
  common/tracks    : pt, eta, phi, d0, z0, mask, n        (LAB; d0/z0 in mm)
  common/photons   : pt, eta, phi, mask, n                (LAB)
  common/event     : experiment_id, is_simulation, genweight

  belle2/tracks    : pCMS, thetaCMS, phiCMS, charge, drCMS, dzCMS, pValue,
                     nCDCHits, pionIDNN, kaonIDNN, protonIDNN, electronIDNN,
                     muonIDNN, cosToThrustOfEvent
  belle2/photons   : ECMS, thetaCMS, phiCMS, pCMS, clusterTiming,
                     beamBackgroundSuppression, fakePhotonSuppression,
                     cosToThrustOfEvent
                     (LAB pt/theta/d0/z0/phi → /common only; phiCMS here
                      is the CMS-frame azimuth — see Frames & Units)
  belle2/ks0s      : M, pCMS, thetaCMS, phiCMS, cosToThrustOfEvent,
                     cosHelicityAngleMomentum, flightDistance,
                     flightDistanceErr, flightTime, flightTimeErr
  belle2/lams      : (same 10 variables as ks0s)
  belle2/kl0s      : ECMS, pCMS, thetaCMS, phiCMS, cosToThrustOfEvent,
                     klmClusterKlId, klmClusterLayers
  belle2/jets      : pt, px, py, pz, eta, phi, E, theta, NParticlesInJet
                     (Not currently implemented)
  belle2/event     : nCharged, nPhotons, nKL, nV0, nLam, numParticlesTotal,
                     beamEnergy, EVisMiss, pMiss, pMissCosTheta, qt, thrust,
                     thrustAxisCosTheta, isMC (self-label, cross-checked)
  truth/<group>    : tracks/photons: mcPDG, genMotherPDG, genGrandMotherPDG,
                     genGrandGrandMotherPDG; ks0s/lams/kl0s: mcPDG.

  Every per-object group carries boolean mask (n_events, max_objects) and
  integer n (n_events,); pad slots are 0 with mask False.

Object Selection (steering-level cuts; the converter applies none)
-------------------------------------------------------------------
  Charged tracks : thetaInCDCAcceptance, |dr| < 0.5, |dz| < 2,
                   min(nPXDHits,nSVDHits) > 0, nCDCHits > 0 — acceptance
                   only
  Photons        : E > 0.1 GeV; beam-background/fake-photon suppression and
                   cluster timing ride as written features;
                   EnergyBiasCorrection is applied to real data only
  K_S0 fit       : 0.45 < M < 0.55 GeV, chiProb > 0,
                   cosAngleBetweenMomentumAndVertexVector > 0.98
  Lambda0 fit    : 1.10 < M < 1.135 GeV, chiProb > 0, highQualityVertex
  K_L0 clusters  : klmClusterKlId > 0.01, klmClusterLayers >= 1
                   (KLM-only reconstruction)
  Jets           : not implemented yet

  - NaN/Inf event-level scalars in ROOT become 0 in the H5.

Frames & Units
--------------
  /common uses the LAB frame to match the convention with ATLAS and cms: 
  pt/d0/z0/phi are read from LAB ntuple branches and eta is computed as 
  -ln(tan(theta/2)) from LAB theta. /belle2 uses the CM system frame.
  The azimuth is stored EXPLICITLY in both frames: 
  /common/*-phi is the LAB azimuth about the detector z axis; 
  /belle2/*-phiCMS is the azimuth about the e+e- collision axis. They are 
  NOT interchangeable: the 83 mrad beam crossing angle tilts the CMS->LAB 
  boost by ~33 mrad off detector z, shifting phi by ~10 mrad for 
  relativistic tracks and more for soft Upsilon(4S) decay products. 
  Inputs predating the LAB phi branch skip the common phi key with a 
  warning (phiCMS under /belle2 remains available).

Input format
------------
  ROOT ntuples from basf2 reconstruction. The tree is auto-detected per file 
  when unambiguous; --tree overrides. Framework columns (__production__, 
  __experiment__, __eventType__) become sample provenance metadata. The 
  event weight /common/event/genweight comes from the generatorEventWeight 
  variable (MC-only), falling back to 1.0 when the branch is absent.

Metadata (/metadata attrs)
--------------------------
  converter_version, converter_changelog, experiment, experiment_id (3),
  is_mc, n_events, input_file, n_input_files, input_files_json, slot
  budgets, has_truth + truth_groups, written_genweight_sum/_sum2,
  n_generated + normalization_note, production_tag and sample lookup 
  fields (collision_system, sqrt_s_tev, dsid, process, generator, cross_section_pb) 
  from the built-in table or --sample-table, unit declarations, and 
  schema_json generated from the datasets actually written.

Usage
-----
  python belle2_to_h5_converter.py input.root output.h5 --isMC
  python belle2_to_h5_converter.py input.root output.h5 --isData
  python belle2_to_h5_converter.py 'sub*/ntuple_*.root' merged.h5 --isMC
  python belle2_to_h5_converter.py a.root b.root c.root merged.h5 --isData

  Multiple inputs merge into ONE HDF5 via streaming row-append,
  one input file in RAM at a time. The run-type flag applies to all
  inputs (each file's isMC self-label is still cross-checked); keys
  missing from some input are zero-filled for its rows.
"""

import numpy as np
import h5py
import uproot
import json
import collections
from pathlib import Path
from typing import Dict, Optional
import logging
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

EXPERIMENT_ID = 3   # TREASURE registry: 0 = ATLAS, 1 = CMS, 2 = FCC, 3 = Belle II

# Self-description stamped into every file's /metadata.
# Bump on every behavioral change and add a changelog entry.
CONVERTER_VERSION = '1.0.0'
CONVERTER_CHANGELOG = {
    '1.0.0': ('Initial Belle II event converter: two-layer /common (LAB-frame) '
              ' + /belle2 (CMS-frame/native) layout; '
              'presence-gated /truth tree; mandatory --isMC/--isData stamp '
              'with isMC self-label cross-check; sample provenance from '
              'framework columns; genweight + weight sums; multi-file '
              'streaming merge; tree auto-detection; generated '
              'schema_json.'),
}

# Sample physics metadata keyed by the ntuple's __production__ framework
# column (interim pattern mirroring ATLAS's MC_METADATA dict + lookup):
# {str(production_tag): {collision_system, sqrt_s_tev, dsid, process,
#                        generator, cross_section_pb, ...}}.
# Fill from the Belle II open-data release metadata, or pass
# --sample-table <file.json> with the same layout at conversion time.
# Unknown tags fall back to defaults (collision_system 'ee',
# sqrt_s_tev 0.01058 from the 7.006 GeV beams, everything else 'unknown').
SAMPLE_METADATA: Dict[str, Dict] = {}


@dataclass
class Belle2Config:
    """Configuration for Belle II object multiplicity limits"""
    max_tracks:  int = 30
    max_photons: int = 15
    max_ks0s:    int = 6
    max_lams:    int = 6
    max_kl0s:    int = 8
    max_jets:    int = 4


class Belle2_Converter:
    """Convert Belle II tokenization ntuples to HDF5 format"""

    # Variables per object type (must match ROOT branch names after the object
    # prefix, in the same order as the steering GROUPS definition; the FIRST
    # variable of each list is the validity/mask reference).
    TRACK_VARS = [
        'pCMS', 'thetaCMS', 'phiCMS', 'charge',
        'drCMS', 'dzCMS', 'pValue', 'nCDCHits',
        # LAB-frame set for the /common layer:
        'theta', 'pt', 'd0', 'z0', 'phi',
        'pionIDNN', 'kaonIDNN', 'protonIDNN', 'electronIDNN', 'muonIDNN',
        'cosToThrustOfEvent',
    ]

    PHOTON_VARS = [
        'ECMS', 'thetaCMS', 'phiCMS', 'pCMS',
        'theta', 'pt', 'phi',  # LAB-frame set for /common
        'clusterTiming',
        'beamBackgroundSuppression',
        'fakePhotonSuppression',
        'cosToThrustOfEvent',
    ]

    KS0S_VARS = [
        'M', 'pCMS', 'thetaCMS', 'phiCMS',
        'cosToThrustOfEvent', 'cosHelicityAngleMomentum',
        'flightDistance', 'flightDistanceErr',
        'flightTime', 'flightTimeErr'
    ]

    # Lambda0 group: same 10 variables as V0, fitted under the
    # physical Lambda0 hypothesis; identity carried by the group, not a flag.
    LAM_VARS = [
        'M', 'pCMS', 'thetaCMS', 'phiCMS',
        'cosToThrustOfEvent', 'cosHelicityAngleMomentum',
        'flightDistance', 'flightDistanceErr',
        'flightTime', 'flightTimeErr',
    ]

    KL0_VARS = [
        'ECMS', 'pCMS',
        'thetaCMS', 'phiCMS', 'cosToThrustOfEvent',
        'klmClusterKlId', 'klmClusterLayers',
    ]

    JET_VARS = [
        'pt', 'px', 'py', 'pz', 'eta', 'phi',
        'E', 'theta', 'NParticlesInJet',
    ]

    # Exactly the event-level aliases written in the ntuple.
    EVENT_VARS = [
        'nCharged', 'nPhotons', 'nKL', 'nV0', 'nLam',
        'numParticlesTotal', 'beamEnergy',
        'EVisMiss', 'pMiss', 'pMissCosTheta',
        'qt', 'thrust', 'thrustAxisCosTheta',
        'isMC',   # ntuple self-label (1 MC / 0 data); cross-checked vs stamp
    ]

    # (object_key, branch_prefix, var_list, max_cfg_attr)
    # Per-object count key in the H5 is always 'n' (TREASURE common convention).
    _OBJECT_SPECS = [
        ('tracks',  'cand',  'TRACK_VARS',  'max_tracks'),
        ('photons', 'gamma', 'PHOTON_VARS', 'max_photons'),
        ('ks0s',    'V0',    'KS0S_VARS',     'max_ks0s'),
        ('lams',    'Lam',   'LAM_VARS',    'max_lams'),
        ('kl0s',    'KL',    'KL0_VARS',    'max_kl0s'),
        ('jets',    'jet',   'JET_VARS',    'max_jets'),
    ]

    # /common object mapping: cross-experiment contract keys in LAB frame. 
    # Values are ntuple variables of the same group, except eta,
    # computed as -ln(tan(theta/2)) from the LAB theta branch.
    # phi comes from the LAB phi branch, NOT from phiCMS: the crossing-
    # angle tilt makes the two frames' azimuths differ (see Frames &
    # Units); phiCMS is stored under /belle2. Only tracks/photons have
    # common-layer keys; V0/Lam/KL live under /belle2 only.
    COMMON_OBJECT_MAP = {
        'tracks':  {'pt': 'pt', 'eta': 'theta', 'phi': 'phi',
                    'd0': 'd0', 'z0': 'z0'},
        'photons': {'pt': 'pt', 'eta': 'theta', 'phi': 'phi'},
    }

    COMMON_FEED_VARS = {g: set(m.values())
                        for g, m in COMMON_OBJECT_MAP.items()}

    # Unit conversion at the /common boundary: basf2 documents d0/z0 in units 
    # of 'cm', but ATLAS and FCC both declare units_d0_z0='mm' for the shared 
    # layer, so the cross-experiment contract uses mm. 
    # Conversion happens ONCE, at the boundary.
    # pt/eta/phi need no scale (GeV / dimensionless / radians
    # coincide).
    COMMON_UNIT_SCALES = {'d0': 10.0, 'z0': 10.0}

    # MC truth layer: a SEPARATE top-level /truth tree mirroring the reconstruction 
    # groups, written only when the truth branches exist (data ntuples have none). 
    # Truth slots share the reconstruction ranking, so mask/n are copied from the 
    # recon group.
    TRUTH_BY_GROUP = [
        ('tracks',  'cand',  ['mcPDG', 'genMotherPDG',
                              'genGrandMotherPDG', 'genGrandGrandMotherPDG']),
        ('photons', 'gamma', ['mcPDG', 'genMotherPDG',
                              'genGrandMotherPDG', 'genGrandGrandMotherPDG']),
        ('ks0s', 'V0',   ['mcPDG']),
        ('lams', 'Lam',  ['mcPDG']),
        ('kl0s', 'KL',   ['mcPDG']),
    ]

    @staticmethod
    def _eta_from_theta(theta: np.ndarray) -> np.ndarray:
        """eta = -ln tan(theta/2). Empty slots (theta zeroed by masking) -> 0."""
        eta = np.zeros_like(theta)
        good = theta > 0
        eta[good] = -np.log(np.tan(theta[good] / 2.0))
        return eta.astype(np.float32)

    def __init__(self, config: Optional[Belle2Config] = None,
                 is_mc: bool = True, sample_metadata: Optional[Dict] = None,
                 tree_name: Optional[str] = None):
        self.config = config or Belle2Config()
        # Run type is stamped at conversion time (mirrors the steering's
        # --isMC flag); common/event/is_simulation follows the ATLAS/FCC
        # convention (1 = MC, 0 = real data).
        self.is_mc = bool(is_mc)
        self.sample_metadata = dict(SAMPLE_METADATA)
        if sample_metadata:
            self.sample_metadata.update(sample_metadata)
        # ROOT tree name: None = auto-detect per file (row 17).
        self.tree_name = tree_name
        self.input_name = ''

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def _resolve_tree_name(self, root_file, filepath: str) -> str:
        """--tree wins; otherwise take the tree name from the file itself."""
        if self.tree_name:
            return self.tree_name
        names = []
        for k in root_file.keys():
            base = k.split(';')[0]
            if base not in names:
                names.append(base)
        if len(names) == 1:
            logger.info(f"  auto-detected tree '{names[0]}'")
            return names[0]
        if 'DataTree' in names:
            logger.warning(f"  multiple trees {names}; using DataTree "
                           f"(--tree overrides)")
            return 'DataTree'
        raise ValueError(
            f"cannot auto-detect ROOT tree in {filepath}: found {names}; "
            f"pass --tree <name>")

    def read_root_file(self, filepath: str) -> Dict:
        """Read Belle II ROOT file and convert to structured arrays."""
        logger.info(f"Reading ROOT file: {filepath}")
        try:
            root_file = uproot.open(filepath)
            tree = root_file[self._resolve_tree_name(root_file, filepath)]

            all_branches = []
            for grp_key, pfx, var_attr, max_attr in self._OBJECT_SPECS:
                mx = getattr(self.config, max_attr)
                vars_ = getattr(self, var_attr)
                for i in range(1, mx + 1):
                    for var in vars_:
                        branch = f"{pfx}{i}_{var}"
                        if branch in tree.keys():
                            all_branches.append(branch)

            for var in self.EVENT_VARS:
                if var in tree.keys():
                    all_branches.append(var)

            logger.info(f"Reading {len(all_branches)} branches...")
            arrays = tree.arrays(all_branches, library="np")

            result = {}
            for grp_key, pfx, var_attr, max_attr in self._OBJECT_SPECS:
                result[grp_key] = self._process_objects(
                    arrays,
                    pfx=pfx,
                    vars_=getattr(self, var_attr),
                    mx=getattr(self.config, max_attr),
                    label=grp_key,
                )
            result['event_info'] = self._process_event_info(arrays)

            if 'isMC' in tree.keys():
                label = result['event_info']['isMC']
                frac_mc = float(np.mean(np.asarray(label) > 0.5))
                claimed = 1.0 if self.is_mc else 0.0
                if abs(frac_mc - claimed) > 0.5:
                    raise ValueError(
                        "run-type mismatch: ntuple self-labels "
                        f"isMC={frac_mc:.3f} (event mean) but converter was "
                        f"invoked with {'--isMC' if self.is_mc else '--isData'}")
                logger.info("  ntuple isMC self-label agrees with run-type flag")
            else:
                result['event_info'].pop('isMC', None)
                logger.info("  no isMC self-label branch (pre-B1 ntuple); "
                            "relying on the run-type flag alone")

            # Which source branches actually exist per group: _process_objects
            # zero-fills vars whose branch is absent, so the /common mapping
            # must never trust group-dict membership.
            result['__present__'] = {
                grp_key: {var for var in getattr(self, var_attr)
                          if f"{pfx}1_{var}" in tree.keys()}
                for grp_key, pfx, var_attr, _ in self._OBJECT_SPECS
            }

            _MAX_ATTR = {spec[0]: spec[3] for spec in self._OBJECT_SPECS}
            truth_branches = []
            for grp_name, tpfx, tvars in self.TRUTH_BY_GROUP:
                if f"{tpfx}1_isSignal" not in tree.keys():
                    continue
                for i in range(1, getattr(self.config, _MAX_ATTR[grp_name]) + 1):
                    for var in tvars:
                        branch = f"{tpfx}{i}_{var}"
                        if branch in tree.keys():
                            truth_branches.append(branch)
            if truth_branches:
                arrays = tree.arrays(all_branches + truth_branches, library="np")
            truth = {}
            for grp_name, tpfx, tvars in self.TRUTH_BY_GROUP:
                if f"{tpfx}1_isSignal" not in tree.keys():
                    continue
                td = self._process_objects(
                    arrays, pfx=tpfx, vars_=tvars,
                    mx=getattr(self.config, _MAX_ATTR[grp_name]),
                    label=f"truth/{grp_name}",
                )
                if not td:
                    continue
                if result.get(grp_name) and 'mask' in result[grp_name]:
                    td['mask'] = result[grp_name]['mask']
                    td['n'] = result[grp_name]['n']
                truth[grp_name] = td
            if truth:
                result['truth'] = truth
                logger.info(f"  truth present for: {sorted(truth)}")
            else:
                logger.info("  no truth branches found — no /truth tree "
                            "(real data or pre-truth ntuple)")

            # Framework columns (sample provenance; inert for
            # tokenization) + the generator event weight variable.
            # generatorEventWeight is the opt-in generator weight
            # (MC-only).
            fw_names = [c for c in ('__production__', '__experiment__',
                                    '__eventType__', 'generatorEventWeight',
                                    '__run__','__event__')
                        if c in tree.keys()]
            if fw_names:
                fw = tree.arrays(fw_names, library='np')
                result['__framework__'] = {c: fw[c] for c in fw_names}

            return result

        except Exception as e:
            logger.error(f"Error reading ROOT file: {e}")
            raise

    def _process_objects(
        self, arrays, pfx: str, vars_: list, mx: int, label: str
    ) -> Dict:
        """Generic NaN-aware processing for any ranked-object collection."""
        logger.info(f"Processing {label}...")

        ref_branch = f"{pfx}1_{vars_[0]}"
        if ref_branch not in arrays:
            logger.warning(f"  No data found for {label} (branch {ref_branch} missing)")
            return {}

        n_events = len(arrays[ref_branch])
        d = {var: np.zeros((n_events, mx), dtype=np.float32) for var in vars_}
        d['mask'] = np.zeros((n_events, mx), dtype=bool)

        for i in range(1, mx + 1):
            for var in vars_:
                branch = f"{pfx}{i}_{var}"
                if branch in arrays:
                    d[var][:, i - 1] = arrays[branch].astype(np.float32)

        ref_var = vars_[0]
        for i in range(1, mx + 1):
            branch = f"{pfx}{i}_{ref_var}"
            if branch in arrays:
                d['mask'][:, i - 1] = ~np.isnan(arrays[branch])

        d['n'] = np.sum(d['mask'], axis=1).astype(np.int32)

        inv = ~d['mask']
        for var in vars_:
            d[var][inv] = 0.0

        logger.info(
            f"  {label}: {int(d['n'].sum())} total objects across {n_events} events"
        )
        return d

    def _process_event_info(self, arrays) -> Dict:
        """Process event-level scalar variables."""
        logger.info("Processing event info...")

        ref_var = next((v for v in self.EVENT_VARS if v in arrays), None)
        if ref_var is None:
            logger.warning("No event variables found")
            return {}

        n_events = len(arrays[ref_var])
        info = {}
        for var in self.EVENT_VARS:
            raw = arrays[var].astype(np.float32) if var in arrays else np.zeros(n_events, dtype=np.float32)
            info[var] = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

        logger.info(f"  Processed {len(info)} event-level variables for {n_events} events")
        return info

    # ------------------------------------------------------------------
    # Saving (streaming: ONE expandable HDF5, input files appended one
    # at a time so RAM stays bounded per input file)
    # ------------------------------------------------------------------

    @staticmethod
    def _append_group(g, mapping, offset, total):
        """Append this file's rows to per-key datasets inside group g.
        Datasets are chunked + resizable; keys first seen in a later file
        are zero-backfilled for earlier rows, keys absent from the current
        file are zero-filled for its rows."""
        for name, arr in mapping.items():
            arr = np.asarray(arr)
            if name in g:
                ds = g[name]
                ds.resize(total, axis=0)
                ds[offset:total] = arr
            else:
                ds = g.create_dataset(
                    name, shape=(total,) + arr.shape[1:],
                    maxshape=(None,) + arr.shape[1:],
                    chunks=True, compression='gzip', dtype=arr.dtype)
                if offset:
                    ds[:offset] = 0
                ds[offset:total] = arr
        for name in g:
            if name not in mapping and g[name].shape[0] == offset:
                g[name].resize(total, axis=0)   # zero-filled rows

    def _append_data(self, f, data, state):
        """Write one file's processed dict, growing the shared datasets."""
        n_ev = (len(next(iter(data['event_info'].values())))
                if data.get('event_info') else 0)
        offset = state['n_ev']
        total = offset + n_ev
        state['n_ev'] = total

        # ── /common : cross-experiment contract ──────────────────────
        ce = f.require_group('common/event')
        cev = {'experiment_id': np.full(n_ev, EXPERIMENT_ID, dtype=np.int8),
               'is_simulation': np.full(n_ev, int(self.is_mc), dtype=np.int8)}
        # Generator event weight: sourced from
        # the generatorEventWeight variable (MC-only). Files without the
        # branch (real data) fall back to 1.0 — the
        # convention for unweighted samples. Sums accumulate
        # across all input files.
        fw_in = data.get('__framework__', {})
        if n_ev:
            if 'generatorEventWeight' in fw_in:
                genw = np.nan_to_num(
                    np.asarray(fw_in['generatorEventWeight'],
                               dtype=np.float32), nan=0.0)
            else:
                genw = np.ones(n_ev, dtype=np.float32)
                logger.warning("  generatorEventWeight branch missing — "
                               "genweight falls back to 1.0 (real data or "
                               "pre-W1 ntuple)")
            cev['genweight'] = genw
            state['genw_sum'] += float(genw.sum())
            state['genw_sum2'] += float((genw ** 2).sum())
            state['has_genw'] = True
        self._append_group(ce, cev, offset, total)

        # /common object groups: a key is written only if its source
        # BRANCH exists in this input (see __present__ note).
        present = data.get('__present__', {})
        for grp_name, keymap in self.COMMON_OBJECT_MAP.items():
            src = data.get(grp_name)
            if not src:
                logger.warning(f"  Skipping common/{grp_name} (no data)")
                continue
            cgrp = f.require_group(f'common/{grp_name}')
            mapping = {}
            for common_key, src_var in keymap.items():
                if src_var not in present.get(grp_name, set()):
                    logger.warning(
                        f"  common/{grp_name}/{common_key}: source branch "
                        f"'{grp_name}/{src_var}' missing — ntuple predates "
                        f"the LAB-frame branches? Skipped.")
                    continue
                if common_key == 'eta':
                    mapping[common_key] = self._eta_from_theta(src[src_var])
                else:
                    mapping[common_key] = src[src_var] * \
                        self.COMMON_UNIT_SCALES.get(common_key, 1.0)
            mapping['mask'] = src['mask']
            mapping['n'] = src['n']
            self._append_group(cgrp, mapping, offset, total)

        # ── /belle2 : experiment-specific layer ──────────────────────
        for spec in self._OBJECT_SPECS:
            grp_name = spec[0]
            if grp_name not in data or not data[grp_name]:
                logger.warning(f"  Skipping belle2/{grp_name} (no data)")
                continue
            # De-duplication: variables that feed /common are read
            # to build the contract but NOT re-stored under /belle2.
            feed = self.COMMON_FEED_VARS.get(grp_name, ())
            native = {k: v for k, v in data[grp_name].items()
                      if k not in feed}
            self._append_group(f.require_group(f'belle2/{grp_name}'),
                               native, offset, total)
        # Event scalars live under /belle2/event (internal 'event_info').
        if data.get('event_info'):
            self._append_group(f.require_group('belle2/event'),
                               data['event_info'], offset, total)
        else:
            logger.warning("  Skipping belle2/event (no data)")

        # ── /truth : separate MC-truth tree (B5d, ATLAS pattern) ─────
        # Written only when truth branches exist; tokenizer never reads it.
        truth_data = data.get('truth', {})
        if truth_data:
            troot = f.require_group('truth')
            for grp_name, td in truth_data.items():
                self._append_group(troot.require_group(grp_name), td,
                                   offset, total)
            state['has_truth'] = True
            state['truth_groups'] |= set(truth_data)

        # ── metadata bookkeeping (attrs written at finalize) ─────────
        state['inputs'].append(self.input_name)
        fw = data.get('__framework__', {})
        if '__production__' in fw and len(fw['__production__']):
            for v in np.asarray(fw['__production__']):
                state['prod_counts'][int(v)] += 1
        if '__experiment__' in fw and len(fw['__experiment__']):
            if not state['experiment_tag']:
                state['experiment_tag'] = str(fw['__experiment__'][0])
        etypes = fw.get('__eventType__')
        if etypes is not None and len(etypes):
            for s in np.array([str(x) for x in etypes]):
                if s != '':
                    state['etype_counts'][s] += 1

    def _write_metadata(self, f, state):
        """Finalize /metadata attrs after all inputs are appended."""
        meta = f.require_group('metadata')
        n_ev = state['n_ev']
        meta.attrs['experiment']    = 'Belle II'
        meta.attrs['experiment_id'] = np.int64(EXPERIMENT_ID)
        meta.attrs['is_mc']         = bool(self.is_mc)
        meta.attrs['n_events']      = np.int64(n_ev)
        meta.attrs['max_tracks']    = self.config.max_tracks
        meta.attrs['max_photons']   = self.config.max_photons
        meta.attrs['max_ks0s']      = self.config.max_ks0s
        meta.attrs['max_lams']      = self.config.max_lams
        meta.attrs['max_kl0s']      = self.config.max_kl0s
        meta.attrs['max_jets']      = self.config.max_jets

        # converter provenance
        meta.attrs['converter_version']   = CONVERTER_VERSION
        meta.attrs['converter_changelog'] = CONVERTER_CHANGELOG.get(CONVERTER_VERSION, '')
        if state['inputs']:
            meta.attrs['input_file']      = state['inputs'][0]
            meta.attrs['n_input_files']   = np.int64(len(state['inputs']))
            meta.attrs['input_files_json'] = json.dumps(state['inputs'])

        # Truth presence, union across inputs.
        meta.attrs['has_truth'] = bool(state['has_truth'])
        if state['has_truth']:
            meta.attrs['truth_groups'] = json.dumps(sorted(state['truth_groups']))

        # Weight bookkeeping: CMS naming so corpus-level MC
        # normalization needs no per-file loading; sums across inputs.
        if state['has_genw']:
            meta.attrs['written_genweight_sum']  = state['genw_sum']
            meta.attrs['written_genweight_sum2'] = state['genw_sum2']

        # Sample metadata: framework tags + lookup table.
        tag = None
        if state['prod_counts']:
            tag = max(state['prod_counts'], key=state['prod_counts'].get)
            meta.attrs['production_tag'] = np.int64(tag)
            if len(state['prod_counts']) > 1:
                logger.warning(f"  __production__ not constant: "
                               f"{len(state['prod_counts'])} tags")
        if state['experiment_tag']:
            meta.attrs['experiment_tag'] = state['experiment_tag']
        if state['etype_counts']:
            tot = sum(state['etype_counts'].values())
            fr = {s: n / tot for s, n in state['etype_counts'].items()}
            meta.attrs['event_type_most_frequent'] = max(fr, key=fr.get)
            meta.attrs['event_types_json'] = json.dumps(fr)
        sample = self.sample_metadata.get(str(tag), {}) if tag is not None else {}
        meta.attrs['collision_system'] = sample.get('collision_system', 'ee')
        meta.attrs['sqrt_s_tev']       = float(sample.get('sqrt_s_tev', 0.01058))
        meta.attrs['dsid']             = int(sample.get('dsid', 0))
        meta.attrs['process']          = sample.get('process', 'unknown')
        meta.attrs['generator']        = sample.get('generator', 'unknown')
        meta.attrs['cross_section_pb'] = float(sample.get('cross_section_pb', 0.0))
        # Run-independent MC normalizes as a
        # per-SAMPLE constant (cross section x generated count), never a
        # per-event weight. n_generated = 0 means unknown (fill from the
        # production record when known); per-event genweight stays flat
        # for such samples by construction.
        meta.attrs['n_generated'] = int(sample.get('n_generated', 0))
        meta.attrs['normalization_note'] = (
            'per-sample constants (cross_section_pb, n_generated) govern '
            'absolute normalization of run-independent MC; genweight is '
            'the per-event generator weight (flat here), NOT a sampling '
            'weight')

        # Units
        meta.attrs['units_pt']     = 'GeV'
        meta.attrs['units_energy'] = 'GeV'
        meta.attrs['units_angles'] = 'radians'
        meta.attrs['units_d0_z0']  = 'mm'
        meta.attrs['units_belle2_layer'] = ('basf2 native: lengths in cm '
                                            '(drCMS/dzCMS, flight distances), '
                                            'momenta in GeV, angles in '
                                            'radians; LAB contract keys live '
                                            'only in /common')

        # Schema manifest, generated from the datasets ACTUALLY written
        # (cannot drift, and stays honest for mixed-schema multi-file runs).
        def _keys(path, skip=()):
            return [k for k in f[path].keys() if k not in skip] \
                if path in f else []
        schema = {
            'version': CONVERTER_VERSION,
            'common/event': _keys('common/event'),
            'common/objects': {g: _keys(f'common/{g}', ('mask', 'n'))
                               for g in f['common'] if g != 'event'},
            'belle2/objects': {g: _keys(f'belle2/{g}', ('mask', 'n'))
                               for g in f['belle2'] if g != 'event'},
            'belle2/event': _keys('belle2/event'),
            'per_object_extras': ['mask', 'n'],
            'units': {'common': {'pt': 'GeV', 'eta': 'dimensionless',
                                 'phi': 'radians', 'd0': 'mm', 'z0': 'mm'},
                      'belle2': ('basf2 native (CMS frame; lengths in cm); '
                                 'LAB contract keys only in /common')},
            'dtypes': {'variables': 'float32', 'n': 'int32', 'mask': 'bool',
                       'experiment_id': 'int8', 'is_simulation': 'int8',
                       'genweight': 'float32'},
        }
        if 'truth' in f:
            schema['truth/objects'] = {g: _keys(f'truth/{g}', ('mask', 'n'))
                                       for g in f['truth']}
        meta.attrs['schema_json'] = json.dumps(schema)

    # ------------------------------------------------------------------
    # Top-level conversion
    # ------------------------------------------------------------------

    def convert_files(self, input_files, output_file: str):
        """Convert several ROOT inputs into ONE HDF5 (streaming append)."""
        if not input_files:
            raise ValueError("no input files given")
        state = {'n_ev': 0, 'inputs': [], 'has_truth': False,
                 'truth_groups': set(), 'has_genw': False,
                 'genw_sum': 0.0, 'genw_sum2': 0.0,
                 'prod_counts': collections.Counter(),
                 'etype_counts': collections.Counter(),
                 'experiment_tag': ''}
        for k, path in enumerate(input_files):
            self.input_name = Path(path).name
            data = self.read_root_file(path)
            with h5py.File(output_file, 'w' if k == 0 else 'a') as f:
                self._append_data(f, data, state)
        with h5py.File(output_file, 'a') as f:
            self._write_metadata(f, state)
        logger.info(f"Saved {state['n_ev']} events from "
                    f"{len(state['inputs'])} file(s) to {output_file}")

    def convert(self, input_file: str, output_file: str):
        """Full conversion pipeline (single file)."""
        self.convert_files([input_file], output_file)


def main():
    import argparse
    import glob as _glob
    parser = argparse.ArgumentParser(
        description='Convert Belle II ntuple(s) to HDF5')
    parser.add_argument('input', nargs='+',
                        help='Input ROOT file path(s); shell-style globs '
                             'are expanded (quote them). All inputs merge '
                             'into ONE output file, appended row-wise.')
    parser.add_argument('output', help='Output HDF5 file path')
    parser.add_argument('--tree', default=None,
                        help='ROOT tree name (default: auto-detected '
                             'from each input file)')
    parser.add_argument('--max-tracks',  type=int, default=30)
    parser.add_argument('--max-photons', type=int, default=15)
    parser.add_argument('--max-ks0s',    type=int, default=6)
    parser.add_argument('--max-lams',    type=int, default=6)
    parser.add_argument('--max-kl0s',    type=int, default=8)
    parser.add_argument('--max-jets',    type=int, default=4)
    run_type = parser.add_mutually_exclusive_group(required=True)
    run_type.add_argument('--isMC',   action='store_true',
                          help='input is simulated collision (is_simulation=1)')
    run_type.add_argument('--isData', action='store_true',
                          help='input is real collision data (is_simulation=0)')
    parser.add_argument('--sample-table', default=None,
                        help='JSON dict {production_tag: {sample metadata}} '
                             'merged over the built-in SAMPLE_METADATA table')
    args = parser.parse_args()

    inputs = []
    for pat in args.input:
        hits = sorted(_glob.glob(pat))
        inputs.extend(hits if hits else [pat])
    if not inputs:
        parser.error('no input files matched')
    logger.info(f"{len(inputs)} input file(s) -> {args.output}")

    sample_metadata = None
    if args.sample_table:
        with open(args.sample_table) as fh:
            sample_metadata = json.load(fh)

    config = Belle2Config(
        max_tracks=args.max_tracks,
        max_photons=args.max_photons,
        max_ks0s=args.max_ks0s,
        max_lams=args.max_lams,
        max_kl0s=args.max_kl0s,
        max_jets=args.max_jets,
    )
    Belle2_Converter(config, is_mc=args.isMC,
                     sample_metadata=sample_metadata,
                     tree_name=args.tree).convert_files(inputs, args.output)


if __name__ == "__main__":
    main()
