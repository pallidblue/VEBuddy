import matplotlib.pyplot as plt
import numpy as np
import fishualize as fish
import mne

from pathlib import Path
from Classifier import (
    evaluate_direct_cca,
    split_recorded_data,
    train_and_evaluate,
    cross_validate_blocks,
)
from features import extract_cca_features
from preprocessing import (
    CLASS_FREQUENCIES,
    create_trial_epochs,
    load_and_preprocess_xdf,
)
# fun fish themed plotting, so not important for any actual analysis just for fun
FISH_OPTION = "Trimma_lantana" # any name from fish.fish_palettes()

def get_class_colors(n, option=FISH_OPTION):
    """Return n colors from a fishualize palette as a list."""
    palette = fish.fish(n_colors=n, option=option)
    if callable(palette):  # matplotlib colormap -> sample n colors from it
        return [palette(i / max(n - 1, 1)) for i in range(n)]
    return list(palette)   # already a list of colors

N_HARMONICS = 2
XDF_FILE = "test1.xdf"
EEG_CHANNELS_TO_INCLUDE = ["C3", "Cz", "C4", "P3", "P4"]
PLOT_CHANNEL = ['P3', 'P4']


def plot_class_epochs(epochs, epoch_data, labels, class_frequencies, channel_name="P3"):
    """Plot one trial per class and each class's average single-sided FFT."""
    if channel_name not in epochs.ch_names:
        raise ValueError(
            f"Channel {channel_name!r} is unavailable; choose from {epochs.ch_names}"
        )

    channel_index = epochs.ch_names.index(channel_name)
    sfreq = float(epochs.info["sfreq"])
    n_samples = epoch_data.shape[-1]
    times = epochs.times
    
    window = np.hanning(n_samples)
    window_sum = window.sum()
    fft_frequencies = np.fft.rfftfreq(n_samples, d=1 / sfreq)

    figure, (time_axis, spectrum_axis) = plt.subplots(2, 1, figsize=(11, 7))
    colors = get_class_colors(len(class_frequencies))   
    for class_index, frequency in enumerate(class_frequencies):
        class_epochs = epoch_data[labels == class_index, channel_index, :]
        if len(class_epochs) == 0:
            continue

        time_axis.plot(
            times,
            class_epochs[0] * 1e6,
            label=f"{frequency} Hz stimulus",
            linewidth=0.9,
            color=colors[class_index],
        )

        centered_epochs = class_epochs - class_epochs.mean(axis=1, keepdims=True)
        magnitudes = 2 * np.abs(
            np.fft.rfft(centered_epochs * window, axis=1)
        ) / window_sum
        magnitudes[:, 0] *= 0.5
        if n_samples % 2 == 0:
            magnitudes[:, -1] *= 0.5
        spectrum_axis.plot(
            fft_frequencies,
            magnitudes.mean(axis=0) * 1e6,
            label=f"{frequency} Hz stimulus",
            linewidth=1.2,
            color=colors[class_index],
        )
        spectrum_axis.axvline(frequency, color=colors[class_index], linestyle=":", linewidth=0.8)

    time_axis.set_title(f"Example epochs: {channel_name}")
    time_axis.set_xlabel("Time from stimulus onset (s)")
    time_axis.set_ylabel("EEG amplitude (uV)")
    time_axis.legend()
    time_axis.grid(alpha=0.2)

    spectrum_axis.set_title(f"Mean FFT magnitude across trials: {channel_name}")
    spectrum_axis.set_xlabel("Frequency (Hz)")
    spectrum_axis.set_ylabel("Amplitude (uV)")
    spectrum_axis.set_xlim(5, 30)
    spectrum_axis.legend()
    spectrum_axis.grid(alpha=0.2)

    figure.tight_layout()
    return figure
def plot_all_channels(epochs, labels, class_frequencies, fmin=5, fmax=30):
    eeg_epochs = epochs.copy().pick("eeg")
    data = eeg_epochs.get_data()                      # (trials, channels, samples)
    names = eeg_epochs.ch_names
    n = data.shape[-1]
    freqs = np.fft.rfftfreq(n, 1 / eeg_epochs.info["sfreq"])
    win = np.hanning(n)
    mask = (freqs >= fmin) & (freqs <= fmax)
    colors = get_class_colors(len(class_frequencies))

    fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.2 * len(names)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, ch_idx, name in zip(axes, range(len(names)), names):
        for c, f in enumerate(class_frequencies):
            x = data[labels == c, ch_idx, :]
            x = x - x.mean(axis=1, keepdims=True)
            mag = 2 * np.abs(np.fft.rfft(x * win, axis=1)) / win.sum()
            ax.plot(freqs[mask], mag.mean(0)[mask] * 1e6, color=colors[c], label=f"{f} Hz")
            ax.axvline(f, ls=":", lw=0.7, color=colors[c])
        ax.set_ylabel(f"{name} (uV)")
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.tight_layout()
    return fig
    
def main():
    raw, events, event_id, metadata = load_and_preprocess_xdf(
        XDF_FILE,
        include_channels=EEG_CHANNELS_TO_INCLUDE,
    )
    epochs = create_trial_epochs(raw, events, event_id, metadata)

    epoch_data = epochs.get_data()
    labels = epochs.metadata["class_index"].to_numpy(dtype=int)
    block_numbers = epochs.metadata["block"].to_numpy(dtype=int)
    available_blocks = np.sort(np.unique(block_numbers))
    if len(available_blocks) < 2:
        raise ValueError("Recorded-data evaluation needs at least two blocks")

    test_block_count = min(2, len(available_blocks) - 1)
    test_blocks = available_blocks[-test_block_count:]
    all_features = extract_cca_features(
        epoch_data,
        sfreq=raw.info["sfreq"],
        class_freqs=CLASS_FREQUENCIES,
        n_harmonics=N_HARMONICS,
    )
    train_features, train_labels, test_features, test_labels = split_recorded_data(
        all_features,
        labels,
        block_numbers,
        test_blocks,
    )

    print(f"Recording: {XDF_FILE}")
    print(f"Sampling rate: {raw.info['sfreq']} Hz; channels: {len(epochs.ch_names)}")
    print(f"Epochs: {len(epochs)}; event IDs: {event_id}")
    print(f"Training blocks: {available_blocks[:-test_block_count].tolist()}")
    print(f"Held-out test blocks: {test_blocks.tolist()}")
    print(f"Training trials: {len(train_labels)}; test trials: {len(test_labels)}")

    evaluate_direct_cca(
        test_features,
        test_labels,
        title="Direct CCA on held-out blocks",
    )
    train_and_evaluate(
        train_features,
        train_labels,
        test_features,
        test_labels,
        title="CCA features + SVM",
    )
    cross_validate_blocks(
        all_features,
        labels,
        block_numbers,
        title="Cross-validation across blocks",
    )

    figure = plot_all_channels(epochs, labels, CLASS_FREQUENCIES)
    plot_path = Path(XDF_FILE).with_name(f"{Path(XDF_FILE).stem}_all_channels_fft.png")
    if plt.get_backend().lower() not in {"agg", "pdf", "ps", "svg", "template"}:
        plt.show()

if __name__ == "__main__":
    main()