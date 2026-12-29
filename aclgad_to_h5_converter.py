"""Convert AC-LGAD simulation files (Parquet) to the Treasure HDF5 format.

WHAT THIS SCRIPT DOES
---------------------
An AC-LGAD is a silicon sensor. When a particle crosses it, several readout pads
("channels") see a signal at the same time, because the charge is shared between them.

The simulation writes a Parquet table with ONE ROW PER CHANNEL:

    event_id | channel_id | peak_voltage_mV | toa_ns | ...
    ---------|------------|-----------------|--------|----
        0    |     0      |      -15.6      |  0.40  |
        0    |     1      |     -102.5      |  0.25  |
        0    |     2      |      -11.0      |  0.28  |
        0    |     3      |      -14.2      |  0.39  |
        1    |     0      |       ...       |  ...   |

The Treasure tokenizer instead wants ONE ROW PER EVENT, with the channels side by side.
So each quantity becomes a 2D array of shape [events, channels]:

    peak_voltage = [[-15.6, -102.5, -11.0, -14.2],     <- event 0
                    [ ...                       ]]     <- event 1

Going from the first layout to the second is the main job of this script.

Only the "high-level" columns are read (one number per channel, such as the peak voltage).
The full waveforms (time_ns, current_uA, voltage_mV) are left in the Parquet file.


WHAT THE OUTPUT FILE LOOKS LIKE
-------------------------------
E = number of events, C = number of channels per event.

    common/event/                                               shape
        experiment_id         3 for AC-LGAD                     [E]
        is_simulation         always 1 here                     [E]

    aclgad/channels/          <- what the tokenizer reads
        channel_id            pad number                        [E, C]
        x, y                  pad centre, in um                 [E, C]
        amplitude             signal size, in mV (see below)    [E, C]
        peak_voltage          as stored by the simulation, mV   [E, C]
        peak_current          in uA                             [E, C]
        toa                   time of arrival, in ns            [E, C]
        tot                   time over threshold, in ns        [E, C]
        mask                  True = real channel, False = padding  [E, C]
        n                     number of real channels           [E]

    aclgad/event/
        event_id              event number in the input file    [E]
        source_file_index     which input file it came from     [E]

    truth/particle/           <- the "right answers"; never give these to the tokenizer
        particle_id           see PARTICLE_IDS below            [E]
        entry_x, entry_y      where the particle hit, in um     [E]
        theta, phi            its direction, in degrees         [E]
        sampled_energy        random energy draw (unit not stated in the input)  [E]
        deposited_eh_pairs    electron-hole pairs created       [E]

    metadata/                 units, input file names and the full sensor configuration

About `amplitude`: the simulated pulses are negative, so a big signal has a very negative
peak_voltage. `amplitude` flips the sign, so that a bigger number means a bigger signal.
The log-scaling used before tokenizer training needs this.


HOW TO RUN IT
-------------
    python aclgad_to_h5_converter.py -i file1.parquet file2.parquet -o output.h5
"""

import argparse
import json
import h5py
import numpy as np
import pyarrow.parquet as pq


# ----------------------------------------------------------------------------------------
# Lookup tables
# ----------------------------------------------------------------------------------------

# HDF5 stores numbers more easily than text, so each particle type gets a fixed number.
# To support a new particle type, add a line with a new number. Do not renumber old ones,
# or files made earlier would be read wrongly.
PARTICLE_IDS = {
    "120 GeV proton": 0,
    "1 GeV electron": 1,
    "511 keV electron": 2,
    "1064 nm IR laser": 3,
    "1 MeV proton": 4,
}

# The two tables below translate names.
#   left:  the name we use in the HDF5 output
#   right: the column name in the Parquet input

# Measured quantities: a different value for each channel.
CHANNEL_COLUMNS = {
    "peak_voltage": "peak_voltage_mV",
    "peak_current": "peak_current_uA",
    "toa": "toa_ns",
    "tot": "tot_ns",
}

# True quantities: one value per event, which the Parquet file repeats for every channel.
TRUTH_COLUMNS = {
    "entry_x": "entry_x_um",
    "entry_y": "entry_y_um",
    "theta": "theta_deg",
    "phi": "phi_deg",
    "sampled_energy": "sampled_energy",
    "deposited_eh_pairs": "deposited_eh_pairs",
}


# ----------------------------------------------------------------------------------------
# The converter
# ----------------------------------------------------------------------------------------


class ACLGADConverter:
    """Reads one or more Parquet files and writes a single HDF5 file.

    The steps, in the order they run:
        convert()             runs everything and writes the output file
          -> _read_file()       Parquet table -> [events, channels] arrays, with checks
          -> _convert_file()    renames, adds pad positions, sorts into output groups
               -> _pad()          makes every event the same length

    Args:
        input_files: One file name, or a list of file names.
        max_channels: Number of channel slots per event in the output. If None, use the
            largest number of channels found in the input files.
        polarity: Sign of the pulses, -1 (negative pulses) or +1 (positive pulses).
        experiment_id: Number that identifies the AC-LGAD in Treasure files.
            (The FCC converters use 2.)
    """

    def __init__(self, input_files, max_channels=None, polarity=-1, experiment_id=3):
        # Accept a single file name as well as a list, and always store a list.
        self.input_files = [input_files] if isinstance(input_files, str) else list(input_files)

        self.max_channels = max_channels
        self.polarity = polarity
        self.experiment_id = experiment_id

    # ------------------------------------------------------------------------------------
    # Step 1: read one Parquet file
    # ------------------------------------------------------------------------------------

    def _read_file(self, path):
        """Read one Parquet file and reshape it from one row per channel to one per event.

        Returns:
            arrays: dictionary {column name: array of shape [events, channels]}
            config: dictionary with the sensor configuration (geometry, readout, ...)
        """
        # Opening the file reads only its description, not the data.
        parquet = pq.ParquetFile(path)

        # --- Choose the columns -----------------------------------------------------------
        # The * unpacks a collection into this list. We leave out the waveform columns on
        # purpose: they make up almost all of the file size.
        columns = [
            "event_id", "channel_id", "particle_type",
            *CHANNEL_COLUMNS.values(), *TRUTH_COLUMNS.values(),
        ]

        # Stop early, with a clear message, if the file lacks something we need.
        missing = sorted(set(columns) - set(parquet.schema_arrow.names))
        if missing:
            raise KeyError(f"{path} is missing columns: {missing}")

        # Now read the data. Each array is still 1D here, with one entry per table row.
        table = parquet.read(columns=columns)
        arrays = {name: table[name].to_numpy() for name in columns}

        # --- Reshape to [events, channels] ------------------------------------------------
        # Find the row order that sorts by event first, then by channel inside each event.
        # Careful: np.lexsort sorts by its LAST argument first.
        order = np.lexsort((arrays["channel_id"], arrays["event_id"]))

        # List the events, and count how many rows (= channels) each one has.
        event_ids, counts = np.unique(arrays["event_id"], return_counts=True)
        n_channels = int(counts[0])

        # reshape() only works if every event has the same number of channels.
        if np.any(counts != n_channels):
            raise ValueError(f"{path}: events have different numbers of channels")

        # Sort each column (v[order]), then cut it into rows of n_channels values.
        # After this line, arrays["toa_ns"][5, 2] is the time of arrival in the 6th event,
        # 3rd channel (Python counts from 0).
        arrays = {k: v[order].reshape(len(event_ids), n_channels) for k, v in arrays.items()}

        # --- Check that the reshape made sense --------------------------------------------
        # Every event must list the same channels in the same order as the first event.
        if np.any(arrays["channel_id"] != arrays["channel_id"][0]):
            raise ValueError(f"{path}: events have different or repeated channel_id values")

        # There is one particle per event, so its properties must agree across the channels.
        # arrays[name][:, :1] is the first channel's value, kept as a column so that numpy
        # compares it with all the other channels.
        for name in ["particle_type", *TRUTH_COLUMNS.values()]:
            if np.any(arrays[name] != arrays[name][:, :1]):
                raise ValueError(f"{path}: {name} is not the same for all channels of an event")

        # --- Read the sensor configuration ------------------------------------------------
        # The simulation saves its settings as JSON text inside the Parquet file. The keys
        # are bytes, hence the b"..." below. We need it to know where each pad is.
        metadata = parquet.schema_arrow.metadata or {}
        if b"ac_lgad_config" not in metadata:
            raise KeyError(f"{path} has no ac_lgad_config metadata, needed for the pad positions")

        return arrays, json.loads(metadata[b"ac_lgad_config"])

    # ------------------------------------------------------------------------------------
    # Helper: make every event the same length
    # ------------------------------------------------------------------------------------

    def _pad(self, arr, max_len, dtype=np.float32, fill_value=0):
        """Add empty slots on the right until each row has max_len entries.

        Example with max_len = 4:
            [[1, 2, 3]]  ->  [[1, 2, 3, 0]]

        The `mask` array records which slots are real, so nobody mistakes the 0 for data.
        """
        # Start from an array filled with the padding value ...
        out = np.full((len(arr), max_len), fill_value, dtype=dtype)

        # ... then copy the real values into its first columns.
        out[:, : arr.shape[1]] = arr
        return out

    # ------------------------------------------------------------------------------------
    # Step 2: turn the arrays of one file into the output groups
    # ------------------------------------------------------------------------------------

    def _convert_file(self, arrays, config, file_index, max_channels):
        """Build all output arrays for one input file.

        Returns:
            Nested dictionary {group name: {dataset name: array}}, matching the HDF5 layout.
        """
        n_events, n_channels = arrays["channel_id"].shape

        # --- Pad positions ----------------------------------------------------------------
        # The table gives only a channel number. The position of that pad is in the config,
        # as a list where entry number 0 belongs to channel 0, entry 1 to channel 1, etc.
        electrodes = config["geometry"]["electrodes"]
        channel_id = arrays["channel_id"]

        if channel_id.min() < 0 or channel_id.max() >= len(electrodes):
            raise ValueError("channel_id does not index the electrodes in ac_lgad_config")

        pad_x = np.array([e["x_um"] for e in electrodes], dtype=np.float32)
        pad_y = np.array([e["y_um"] for e in electrodes], dtype=np.float32)

        # --- Quantities per channel, shape [events, channels] -----------------------------
        # pad_x[channel_id] looks up the position for every entry of channel_id at once, so
        # the result has the same shape as channel_id.
        channels = {
            # Padding uses -1 here, because 0 is a real channel number.
            "channel_id": self._pad(channel_id, max_channels, np.int32, fill_value=-1),
            "x": self._pad(pad_x[channel_id], max_channels),
            "y": self._pad(pad_y[channel_id], max_channels),
            # Flip the sign for negative pulses, so that bigger means more signal.
            "amplitude": self._pad(self.polarity * arrays["peak_voltage_mV"], max_channels),
        }

        # Copy the measured quantities under their new names.
        for name, column in CHANNEL_COLUMNS.items():
            channels[name] = self._pad(arrays[column], max_channels)

        # The mask is True for real channels and False for padding. We compare the slot
        # numbers 0, 1, 2, ... with the number of real channels.
        # Example with 3 channels and 4 slots: [0, 1, 2, 3] < 3 -> [True, True, True, False]
        channels["mask"] = np.arange(max_channels)[None, :] < np.full((n_events, 1), n_channels)
        channels["n"] = np.full(n_events, n_channels, dtype=np.int32)

        # --- True particle properties, shape [events] -------------------------------------
        # All channels of an event hold the same value (checked in _read_file), so we take
        # the first channel: [:, 0].
        particles = arrays["particle_type"][:, 0]

        unknown = sorted(set(particles) - set(PARTICLE_IDS))
        if unknown:
            raise ValueError(f"Unknown particle_type {unknown}; add it to PARTICLE_IDS")

        particle = {"particle_id": np.array([PARTICLE_IDS[p] for p in particles], dtype=np.int32)}
        for name, column in TRUTH_COLUMNS.items():
            particle[name] = arrays[column][:, 0].astype(np.float32)

        # --- Put everything in its output group -------------------------------------------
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

    # ------------------------------------------------------------------------------------
    # Step 3: run everything and write the output file
    # ------------------------------------------------------------------------------------

    def convert(self, output_file):
        """Read all input files, join them, and write output_file.

        An existing output_file is overwritten.
        """
        # --- Read ---------------------------------------------------------------------------
        # `inputs` is a list with one (arrays, config) pair per file.
        inputs = [self._read_file(path) for path in self.input_files]

        # --- Decide how many channel slots each event gets ----------------------------------
        # In "for arrays, _ in inputs", the _ means: ignore the config here.
        n_stored = max(arrays["channel_id"].shape[1] for arrays, _ in inputs)

        # Use the user's number if given, otherwise the largest number found.
        max_channels = self.max_channels or n_stored

        # Refuse to throw away channels without telling anyone.
        if n_stored > max_channels:
            raise ValueError(f"Events have {n_stored} channels (> max_channels={max_channels})")

        # --- Convert each file --------------------------------------------------------------
        parts = [
            self._convert_file(arrays, config, i, max_channels)
            for i, (arrays, config) in enumerate(inputs)
        ]

        # --- Join the files, one after another ----------------------------------------------
        # All parts have the same groups and datasets, so we loop over those of the first
        # part, and glue the matching arrays together along the event axis.
        groups = {
            group: {k: np.concatenate([part[group][k] for part in parts]) for k in fields}
            for group, fields in parts[0].items()
        }
        n_events = len(groups["common/event"]["experiment_id"])

        # --- Write the arrays ---------------------------------------------------------------
        # gzip makes the file smaller without losing anything. Level 4 is a common
        # compromise between speed and size (1 = fastest, 9 = smallest).
        comp = {"compression": "gzip", "compression_opts": 4}

        # "with" closes the file properly, even if something fails on the way.
        with h5py.File(output_file, "w") as f:
            f.attrs["sample_label"] = "simulation"

            # A group is like a folder, and a dataset is like a file inside it.
            for group, fields in groups.items():
                g = f.create_group(group)
                for k, v in fields.items():
                    g.create_dataset(k, data=v, **comp)

            # --- Write the metadata ---------------------------------------------------------
            # Attributes are small notes attached to a group. They let someone who opens
            # this file later find out what it holds and how it was made.
            meta = f.create_group("metadata")

            # What this file is
            meta.attrs["experiment"] = "AC-LGAD"
            meta.attrs["experiment_id"] = np.int64(self.experiment_id)
            meta.attrs["data_format"] = "ac_lgad_simulation_parquet"
            meta.attrs["is_mc"] = np.True_
            meta.attrs["n_events"] = np.int64(n_events)

            # How it was made
            meta.attrs["max_channels"] = np.int64(max_channels)
            meta.attrs["polarity"] = np.int64(self.polarity)
            meta.attrs["input_files"] = json.dumps(self.input_files)
            meta.attrs["particle_ids"] = json.dumps(PARTICLE_IDS)

            # Units
            meta.attrs["units_position"] = "um"
            meta.attrs["units_voltage"] = "mV"
            meta.attrs["units_current"] = "uA"
            meta.attrs["units_time"] = "ns"
            meta.attrs["units_angles"] = "degrees"

            # Attributes cannot hold dictionaries, so we store those as JSON text.
            # There is one sensor configuration per input file.
            meta.attrs["ac_lgad_configs"] = json.dumps([config for _, config in inputs])

            # A table of contents, for example {"aclgad": {"channels": ["x", "y", ...]}}.
            schema = {}
            for group, fields in groups.items():
                top, sub = group.split("/")
                schema.setdefault(top, {})[sub] = list(fields)
            meta.attrs["schema_json"] = json.dumps(schema)


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------

# This part runs only when the file is started as a script, and not when another Python file
# imports ACLGADConverter from it.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert AC-LGAD simulation Parquet (high-level columns) to Treasure HDF5"
    )

    # nargs="+" means: one or more values.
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
