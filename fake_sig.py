import numpy as np

def generate_artificial_ssvep(class_freqs=(9, 11, 13), n_harmonics=2, noise_std=15, sfreq=125, trial_duration=4.0, trials_per_class=10, n_channels=8, signal_amplitude=10, random_state=42069):
    """Generate class signals as independent epochs matching the paradigm's stimulus trials."""
    if n_harmonics < 1 or trials_per_class < 1 or n_channels < 1:
        raise ValueError("n_harmonics, trials_per_class, and n_channels must be positive")

    rng = np.random.default_rng(random_state)
    n_samples = int(round(sfreq * trial_duration))
    time = np.arange(n_samples) / sfreq
    #initializing lists to store the generated signals (noisy and clean) and SNRs
    noisy_signals = []
    clean_signals = []
    snrs = []

    for frequency in class_freqs:
        clean_class = np.empty((n_channels, n_samples * trials_per_class))
        for trial in range(trials_per_class):
            gains = rng.uniform(0.7, 1.3, size=(n_channels, 1))
            phases = rng.uniform(0, 2 * np.pi, size=(n_harmonics, n_channels, 1))
            epoch = np.zeros((n_channels, n_samples))
            for harmonic in range(1, n_harmonics + 1):
                epoch += (signal_amplitude / harmonic) * np.sin(
                    2 * np.pi * frequency * harmonic * time + phases[harmonic - 1]
                )
            start = trial * n_samples
            clean_class[:, start:start + n_samples] = gains * epoch

        noise = rng.normal(0, noise_std, clean_class.shape)
        noisy_class = clean_class + noise
        clean_signals.append(clean_class)
        noisy_signals.append(noisy_class)
        snrs.append(10 * np.log10(np.mean(clean_class**2) / np.mean(noise**2)))

    return (*noisy_signals, *clean_signals, *snrs)

def segment_data(X, sfreq, segment_length):
    """Split continuous channel data into non-overlapping trial-length epochs."""
    n_samples_segment = int(round(sfreq * segment_length))
    if n_samples_segment < 1:
        raise ValueError("segment_length must be positive")

    n_segments = X.shape[1] // n_samples_segment
    return np.stack([
        X[:, index * n_samples_segment:(index + 1) * n_samples_segment]
        for index in range(n_segments)
    ])

