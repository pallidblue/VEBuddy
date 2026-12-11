import numpy as np
import pyxdf
import mne


iir_filter = {
    "h_freq": 30.0,
    "l_freq": 0.1,
    "method": "iir",
    "iir_params": {"order": 4, "ftype": "butter"},
}

scaling_dict = {"eeg": 1e-6}
CLASS_FREQUENCIES = (9, 11, 13)
PHASES = ("calibration", "test")


def extract_trial_events(eeg_stream, marker_stream):
    """Convert structured LSL trial-start markers to MNE event samples."""
    sfreq = float(eeg_stream["info"]["nominal_srate"][0])
    eeg_start = float(eeg_stream["time_stamps"][0])
    n_eeg_samples = len(eeg_stream["time_series"])
    event_id = {
        f"{phase}/class_{class_index}": phase_index * len(CLASS_FREQUENCIES) + class_index + 1
        for phase_index, phase in enumerate(PHASES)
        for class_index in range(len(CLASS_FREQUENCIES))
    }
    events = []

    for timestamp, marker_sample in zip(marker_stream["time_stamps"], marker_stream["time_series"]):
        marker_text = str(marker_sample if np.ndim(marker_sample) == 0 else marker_sample[0])
        marker_fields = marker_text.split(";")
        if marker_fields[0] != "trial_start":
            continue

        attributes = dict(
            field.split("=", 1)
            for field in marker_fields[1:]
            if "=" in field
        )
        try:
            phase = attributes["phase"]
            class_index = int(attributes["class"])
            frequency = int(attributes["freq"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Malformed trial-start marker: {marker_text}") from error

        if phase not in PHASES or not 0 <= class_index < len(CLASS_FREQUENCIES):
            raise ValueError(f"Unexpected trial-start marker: {marker_text}")
        if frequency != CLASS_FREQUENCIES[class_index]:
            raise ValueError(f"Marker class/frequency mismatch: {marker_text}")

        sample_index = round((float(timestamp) - eeg_start) * sfreq)
        if 0 <= sample_index < n_eeg_samples:
            event_name = f"{phase}/class_{class_index}"
            events.append((sample_index, 0, event_id[event_name]))

    if not events:
        raise ValueError("No in-recording trial_start markers were found in the XDF")

    events.sort(key=lambda event: event[0])
    return np.asarray(events, dtype=int), event_id


def load_and_preprocess_xdf(file_path, target_Hz=50):
    """Load an XDF recording and return filtered EEG, trial events, and event labels."""
    streams, _ = pyxdf.load_xdf(file_path)
    eeg_stream = next(
        stream for stream in streams
        if stream["info"]["type"][0].lower() == "eeg"
    )
    marker_stream = next(
        stream for stream in streams
        if stream["info"]["type"][0].lower() == "markers"
        and stream["info"]["name"][0] == "ssvep_markers"
    )
    events, event_id = extract_trial_events(eeg_stream, marker_stream)

    channel_meta = eeg_stream["info"]["desc"][0]["channels"][0]["channel"]
    channel_names = []
    channel_types = []
    for channel in channel_meta:
        channel_name = channel["label"][0].strip()
        channel_type = channel.get("type", ["eeg"])[0].strip().lower()
        if channel_name.lower() == "bip" or channel_type == "aux":
            channel_type = "misc"
        channel_names.append(channel_name)
        channel_types.append(channel_type)

    eeg_info = eeg_stream["info"]
    raw_info = mne.create_info(
        ch_names=channel_names,
        ch_types=channel_types,
        sfreq=float(eeg_info["nominal_srate"][0]),
    )
    raw = mne.io.RawArray(
        np.asarray(eeg_stream["time_series"]).T,
        raw_info,
        verbose=False,
    )
    raw.apply_function(lambda data: data * scaling_dict["eeg"], picks="eeg")
    eeg_picks = mne.pick_types(raw.info, eeg=True)
    raw.filter(**iir_filter, picks=eeg_picks, phase="forward")
    raw.set_montage(
        mne.channels.make_standard_montage("standard_1020"),
        on_missing="ignore",
    )

    raw.plot_sensors(show_names=True, show=False)

    raw.plot(picks="eeg", duration=10, n_channels=len(eeg_picks), scalings="auto", show=False)

    return raw, events, event_id


def downsampling_and_cropping(epochs, eeg_info, target_Hz=50, tmin=0.2, tmax=0.6):
    """Resample epochs to target_Hz and crop to a selected post-onset interval."""
    if target_Hz <= 0:
        raise ValueError("target_Hz must be positive")

    downsampled_epochs = epochs.copy().resample(sfreq=target_Hz)
    return downsampled_epochs.crop(tmin=tmin, tmax=tmax, include_tmax=False)

