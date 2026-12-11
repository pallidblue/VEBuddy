import numpy as np
from sklearn.cross_decomposition import CCA


def extract_cca_features(X, sfreq, class_freqs, n_harmonics):
    """Return each epoch's CCA correlation with every stimulus frequency.
    shape of features: (n_segments, n_classes) (what classifier expects)"""
    n_segments, n_channels, n_times = X.shape
    if n_harmonics < 1:
        raise ValueError("n_harmonics must be positive")

    cca = CCA(n_components=min(3, n_channels, 2 * n_harmonics))
    features = np.zeros((n_segments, len(class_freqs)))
    time = np.arange(n_times) / sfreq

    for segment_index, segment in enumerate(X):
        for class_index, frequency in enumerate(class_freqs):
            references = np.array([
                signal
                for harmonic in range(1, n_harmonics + 1)
                for signal in (
                    np.sin(2 * np.pi * frequency * harmonic * time),
                    np.cos(2 * np.pi * frequency * harmonic * time),
                )
            ])
            cca.fit(segment.T, references.T)
            x_score, y_score = cca.transform(segment.T, references.T)
            features[segment_index, class_index] = np.corrcoef(
                x_score[:, 0], y_score[:, 0]
            )[0, 1]

    return features 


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
