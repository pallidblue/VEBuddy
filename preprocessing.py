import numpy as np
import pyxdf
import mne
import pandas as pd


CLASS_FREQUENCIES = (9, 11, 13)
TRIAL_DURATION = 4.0
LSL_TIMESTAMP_WRAP_SECONDS = 2**32 / 1000
AUXILIARY_CHANNELS = {"bip", "accx", "accy", "accz"}


def _marker_text(sample):
    if isinstance(sample, (list, tuple, np.ndarray)):
        sample = sample[0]
    return str(sample)

def extract_trial_events(eeg_stream, marker_stream, trial_duration=TRIAL_DURATION):
    """Convert trial_start markers into MNE events and per-trial metadata."""
    eeg_timestamps = np.asarray(eeg_stream["time_stamps"], dtype=float)
    marker_timestamps = np.asarray(marker_stream["time_stamps"], dtype=float)
    sfreq = float(eeg_stream["info"]["nominal_srate"][0])
    n_eeg_samples = len(eeg_stream["time_series"])

    # This EEG XDF has a 32-bit millisecond timestamp rollover; align markers to it.
    wrap_count = round((eeg_timestamps[0] - marker_timestamps[0]) / LSL_TIMESTAMP_WRAP_SECONDS)
    marker_timestamps = marker_timestamps + wrap_count * LSL_TIMESTAMP_WRAP_SECONDS

    event_id = {f"freq_{frequency}": index + 1 for index, frequency in enumerate(CLASS_FREQUENCIES)}
    event_records = []
    marker_samples = marker_stream["time_series"]
    if len(marker_samples) != len(marker_timestamps):
        raise ValueError("Marker timestamps and samples have different lengths")

    for timestamp, sample in zip(marker_timestamps, marker_samples):
        marker_text = _marker_text(sample)
        fields = marker_text.split(";")
        if fields[0] != "trial_start":
            continue

        attributes = dict(field.split("=", 1) for field in fields[1:] if "=" in field)
        try:
            class_index = int(attributes["class"])
            frequency = int(attributes["freq"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Malformed trial_start marker: {marker_text}") from error

        if not 0 <= class_index < len(CLASS_FREQUENCIES):
            raise ValueError(f"Unexpected class index in marker: {marker_text}")
        if CLASS_FREQUENCIES[class_index] != frequency:
            raise ValueError(f"Marker class/frequency mismatch: {marker_text}")

        sample_index = int(np.argmin(np.abs(eeg_timestamps - timestamp)))
        epoch_end = sample_index + round(trial_duration * sfreq)
        if sample_index >= n_eeg_samples or epoch_end >= n_eeg_samples:
            raise ValueError(f"Trial epoch falls outside the EEG recording: {marker_text}")

        event_records.append({
            "sample": sample_index,
            "event_code": event_id[f"freq_{frequency}"],
            "frequency": frequency,
            "class_index": class_index,
            "block": int(attributes["block"]) if "block" in attributes else None,
            "trial": int(attributes["trial"]) if "trial" in attributes else None,
            "marker": marker_text,
        })

    if not event_records:
        raise ValueError("No trial_start markers were found in the XDF")

    event_records.sort(key=lambda record: record["sample"])
    events = np.asarray(
        [[record["sample"], 0, record["event_code"]] for record in event_records],
        dtype=int,
    )
    metadata = pd.DataFrame(event_records).drop(columns=["sample", "event_code", "marker"])
    return events, event_id, metadata


def load_and_preprocess_xdf(file_path, include_channels=None):
    """Load EEG and markers, optionally keeping only selected EEG channels."""
    streams, _ = pyxdf.load_xdf(file_path)
    eeg_stream = next(stream for stream in streams if stream["info"]["type"][0].lower() == "eeg")
    marker_stream = next(stream for stream in streams if stream["info"]["type"][0].lower() == "markers" and stream["info"]["name"][0] == "ssvep_markers")
    events, event_id, metadata = extract_trial_events(eeg_stream, marker_stream)

    channel_meta = eeg_stream["info"]["desc"][0]["channels"][0]["channel"]
    channel_names = [channel["label"][0].strip() for channel in channel_meta]
    channel_types = ["misc" if name.lower() in AUXILIARY_CHANNELS else "eeg" for name in channel_names]

    raw_info = mne.create_info(
        ch_names=channel_names,
        ch_types=channel_types,
        sfreq=float(eeg_stream["info"]["nominal_srate"][0]),
    )
    raw = mne.io.RawArray(
        np.asarray(eeg_stream["time_series"], dtype=float).T * 1e-6,
        raw_info,
        verbose="ERROR",
    )
    available_eeg_channels = [
        name for name, kind in zip(channel_names, channel_types)
        if kind == "eeg"
    ]
    if include_channels is None:
        selected_channels = available_eeg_channels
    else:
        selected_channels = list(include_channels)
        if not selected_channels:
            raise ValueError("include_channels must contain at least one EEG channel")
        unknown_channels = sorted(set(selected_channels) - set(available_eeg_channels))
        if unknown_channels:
            raise ValueError(
                f"Unknown EEG channel(s): {unknown_channels}. "
                f"Available EEG channels: {available_eeg_channels}"
            )

    raw.drop_channels([name for name in channel_names if name not in selected_channels])
    raw.set_montage(mne.channels.make_standard_montage("colin27_1020"), on_missing="ignore")
    raw.notch_filter(
        freqs=(50,),
        method="iir",
        iir_params={"order": 4, "ftype": "butter"},
        phase="forward",
        verbose="ERROR",
    )
    raw.filter(
        l_freq=5,
        h_freq=30,
        picks="eeg",
        method="iir",
        iir_params={"order": 4, "ftype": "butter"},
        phase="forward",
        verbose="ERROR",
    )
    #plot the filtered time series for each channel to check if the filtering worked
    raw.plot(n_channels=len(raw.ch_names), scalings=50e-6, title="Filtered EEG Time Series", show=True, block=True)

    return raw, events, event_id, metadata


def create_trial_epochs(raw, events, event_id, metadata, trial_duration=TRIAL_DURATION):
    """Create one labeled, four-second epoch for each stimulus onset."""

    return mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=0.0,
        tmax=trial_duration,
        baseline=None,
        reject={"eeg": 50e-6},
        flat={"eeg": 1e-6},
        reject_by_annotation=False,
        metadata=metadata,
        preload=True,
        verbose="ERROR",
    )

def main():
    raw, events, event_id, metadata = load_and_preprocess_xdf("test1.xdf")
    epochs = create_trial_epochs(raw, events, event_id, metadata)
    print(f"Sampling rate: {raw.info['sfreq']} Hz")
    print(f"EEG channels: {epochs.ch_names}")
    print(f"Event IDs: {event_id}")
    print(f"Epoch data shape: {epochs.get_data().shape} (trials, channels, samples)")
    print("Kept epochs by stimulus frequency:")
    print(epochs.metadata["frequency"].value_counts().sort_index())
    print(f"Dropped epochs: {len(events) - len(epochs)}")


if __name__ == "__main__":
    main()


