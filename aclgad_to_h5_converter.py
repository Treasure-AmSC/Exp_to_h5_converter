"""Converter for AC-LGAD simulation Parquet files to Treasure HDF5 format.

The input has one row per readout channel, with the same channels in every event.
Only the high-level columns are read; the waveform columns (time_ns, current_uA,
voltage_mV) are left in the Parquet file.

HDF5 layout (E events, C channels):
  common/event     : experiment_id, is_simulation                              [E]
  aclgad/channels  : channel_id, x, y, amplitude, peak_voltage, peak_current,
                     toa, tot, mask                                            [E, C]
                     n                                                         [E]
  aclgad/event     : event_id, source_file_index                               [E]
  truth/particle   : particle_id, entry_x, entry_y, theta, phi,
                     sampled_energy, deposited_eh_pairs                        [E]

`amplitude` is peak_voltage with the pulse polarity removed (the simulated pulses are
negative), so larger always means more signal. Quantities under truth/ are generator
information and should not be used as tokenizer inputs.
"""

import argparse
import json
import h5py
import numpy as np
import pyarrow.parquet as pq

PARTICLE_IDS = {
    "120 GeV proton": 0,
    "1 GeV electron": 1,
    "511 keV electron": 2,
    "1064 nm IR laser": 3,
    "1 MeV proton": 4,
}

# HDF5 name -> Parquet column
CHANNEL_COLUMNS = {
    "peak_voltage": "peak_voltage_mV",
    "peak_current": "peak_current_uA",
    "toa": "toa_ns",
    "tot": "tot_ns",
}
TRUTH_COLUMNS = {
    "entry_x": "entry_x_um",
    "entry_y": "entry_y_um",
    "theta": "theta_deg",
    "phi": "phi_deg",
    "sampled_energy": "sampled_energy",
    "deposited_eh_pairs": "deposited_eh_pairs",
}


class ACLGADConverter:
    def __init__(self, input_files, max_channels=None, polarity=-1, experiment_id=3):
        self.input_files = [input_files] if isinstance(input_files, str) else list(input_files)
        self.max_channels = max_channels
        self.polarity = polarity
        self.experiment_id = experiment_id

    def _read_file(self, path):
        """Return {column: [n_events, n_channels]} sorted by event and channel, and the sensor config."""
        parquet = pq.ParquetFile(path)
        columns = [
            "event_id", "channel_id", "particle_type",
            *CHANNEL_COLUMNS.values(), *TRUTH_COLUMNS.values(),
        ]
        missing = sorted(set(columns) - set(parquet.schema_arrow.names))
        if missing:
            raise KeyError(f"{path} is missing columns: {missing}")
        table = parquet.read(columns=columns)
        arrays = {name: table[name].to_numpy() for name in columns}

        order = np.lexsort((arrays["channel_id"], arrays["event_id"]))
        event_ids, counts = np.unique(arrays["event_id"], return_counts=True)
        n_channels = int(counts[0])
        if np.any(counts != n_channels):
            raise ValueError(f"{path}: events have different numbers of channels")
        arrays = {k: v[order].reshape(len(event_ids), n_channels) for k, v in arrays.items()}
        if np.any(arrays["channel_id"] != arrays["channel_id"][0]):
            raise ValueError(f"{path}: events have different or repeated channel_id values")
        for name in ["particle_type", *TRUTH_COLUMNS.values()]:
            if np.any(arrays[name] != arrays[name][:, :1]):
                raise ValueError(f"{path}: {name} is not the same for all channels of an event")

        metadata = parquet.schema_arrow.metadata or {}
        if b"ac_lgad_config" not in metadata:
            raise KeyError(f"{path} has no ac_lgad_config metadata, needed for the pad positions")
        return arrays, json.loads(metadata[b"ac_lgad_config"])

    def _pad(self, arr, max_len, dtype=np.float32, fill_value=0):
        out = np.full((len(arr), max_len), fill_value, dtype=dtype)
        out[:, : arr.shape[1]] = arr
        return out

    def _convert_file(self, arrays, config, file_index, max_channels):
        n_events, n_channels = arrays["channel_id"].shape
        electrodes = config["geometry"]["electrodes"]
        channel_id = arrays["channel_id"]
        if channel_id.min() < 0 or channel_id.max() >= len(electrodes):
            raise ValueError("channel_id does not index the electrodes in ac_lgad_config")
        pad_x = np.array([e["x_um"] for e in electrodes], dtype=np.float32)
        pad_y = np.array([e["y_um"] for e in electrodes], dtype=np.float32)

        channels = {
            "channel_id": self._pad(channel_id, max_channels, np.int32, fill_value=-1),
            "x": self._pad(pad_x[channel_id], max_channels),
            "y": self._pad(pad_y[channel_id], max_channels),
            "amplitude": self._pad(self.polarity * arrays["peak_voltage_mV"], max_channels),
        }
        for name, column in CHANNEL_COLUMNS.items():
            channels[name] = self._pad(arrays[column], max_channels)
        channels["mask"] = np.arange(max_channels)[None, :] < np.full((n_events, 1), n_channels)
        channels["n"] = np.full(n_events, n_channels, dtype=np.int32)

        particles = arrays["particle_type"][:, 0]
        unknown = sorted(set(particles) - set(PARTICLE_IDS))
        if unknown:
            raise ValueError(f"Unknown particle_type {unknown}; add it to PARTICLE_IDS")
        particle = {"particle_id": np.array([PARTICLE_IDS[p] for p in particles], dtype=np.int32)}
        for name, column in TRUTH_COLUMNS.items():
            particle[name] = arrays[column][:, 0].astype(np.float32)

        return {
            "common/event": {
                "experiment_id": np.full(n_events, self.experiment_id, dtype=np.int8),
                "is_simulation": np.ones(n_events, dtype=np.int8),
            },
            "aclgad/channels": channels,
            "aclgad/event": {
                "event_id": arrays["event_id"][:, 0].astype(np.int64),
                "source_file_index": np.full(n_events, file_index, dtype=np.int32),
            },
            "truth/particle": particle,
        }

    def convert(self, output_file):
        inputs = [self._read_file(path) for path in self.input_files]
        n_stored = max(arrays["channel_id"].shape[1] for arrays, _ in inputs)
        max_channels = self.max_channels or n_stored
        if n_stored > max_channels:
            raise ValueError(f"Events have {n_stored} channels (> max_channels={max_channels})")

        parts = [
            self._convert_file(arrays, config, i, max_channels)
            for i, (arrays, config) in enumerate(inputs)
        ]
        groups = {
            group: {k: np.concatenate([part[group][k] for part in parts]) for k in fields}
            for group, fields in parts[0].items()
        }
        n_events = len(groups["common/event"]["experiment_id"])

        comp = {"compression": "gzip", "compression_opts": 4}
        with h5py.File(output_file, "w") as f:
            f.attrs["sample_label"] = "simulation"
            for group, fields in groups.items():
                g = f.create_group(group)
                for k, v in fields.items():
                    g.create_dataset(k, data=v, **comp)

            meta = f.create_group("metadata")
            meta.attrs["experiment"] = "AC-LGAD"
            meta.attrs["experiment_id"] = np.int64(self.experiment_id)
            meta.attrs["data_format"] = "ac_lgad_simulation_parquet"
            meta.attrs["is_mc"] = np.True_
            meta.attrs["n_events"] = np.int64(n_events)
            meta.attrs["max_channels"] = np.int64(max_channels)
            meta.attrs["polarity"] = np.int64(self.polarity)
            meta.attrs["input_files"] = json.dumps(self.input_files)
            meta.attrs["particle_ids"] = json.dumps(PARTICLE_IDS)
            meta.attrs["units_position"] = "um"
            meta.attrs["units_voltage"] = "mV"
            meta.attrs["units_current"] = "uA"
            meta.attrs["units_time"] = "ns"
            meta.attrs["units_angles"] = "degrees"
            meta.attrs["ac_lgad_configs"] = json.dumps([config for _, config in inputs])
            schema = {}
            for group, fields in groups.items():
                top, sub = group.split("/")
                schema.setdefault(top, {})[sub] = list(fields)
            meta.attrs["schema_json"] = json.dumps(schema)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert AC-LGAD simulation Parquet (high-level columns) to Treasure HDF5"
    )
    parser.add_argument("-i", "--input", nargs="+", required=True,
                        help="One or more Parquet files, stored one after another in the output")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--max_channels", type=int,
                        help="Pad every event to this many channels (default: the number in the files)")
    parser.add_argument("--polarity", type=int, choices=[-1, 1], default=-1,
                        help="Sign of the pulses; amplitude = polarity * peak_voltage")
    args = parser.parse_args()

    ACLGADConverter(
        args.input, max_channels=args.max_channels, polarity=args.polarity
    ).convert(args.output)
