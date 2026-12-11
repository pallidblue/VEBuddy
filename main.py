######################################################
# Seminarprojekt , SE (709.005)
#----------------------------------------------------
# Code written by: Michael Angleitner 
# michael.angleitner@tugraz.at
######################################################
import matplotlib.pyplot as plt
import numpy as np
from fake_sig import generate_artificial_ssvep
from Classifier import (
    create_calibration_test_segments,
    evaluate_direct_cca,
    train_and_evaluate,
)
from features import extract_cca_features
 

# Parameters that repeat
sfreq = 125 # this is sampling rate to generate the artificial signal, fs of the EEG should also be 125 Hz
n_channels = 8
noise_std = 15
trial_duration = 4.0
calibration_trials_per_class = 30
test_trials_per_class = 20
trials_per_class = calibration_trials_per_class + test_trials_per_class
n_harmonics = 2
random_state = 42069
class_freqs = [9, 11, 13]

def main():
    # Exercise 2.1: Generate artificial SSVEP signals
    (
        X1, X2, X3,
        sig1, sig2, sig3,
        snr1, snr2, snr3,
    ) = generate_artificial_ssvep(
        class_freqs=class_freqs,
        n_harmonics=n_harmonics,
        noise_std=noise_std,
        sfreq=sfreq,
        trial_duration=trial_duration,
        trials_per_class=trials_per_class,
        n_channels=n_channels,
        random_state=random_state,
    ) 
    # Comment: Return the generated signals for both classes (X1, X2),
    # the underlying clean signals (sig1, sig2), and the computed SNRs (snr1, snr2).

    for class_index, snr in enumerate((snr1, snr2, snr3)):
        print(f"SNR class {class_index + 1}: {snr:.2f} dB")

    # now plot the generated signals and the underlying clean signals for each class
    for class_index, (X, sig) in enumerate(zip((X1, X2, X3), (sig1, sig2, sig3))):
        plt.figure(figsize=(12, 6))
        plt.subplot(2, 1, 1)
        plt.title(f"Class {class_index + 1} - Noisy Signal")
        plt.plot(X[0], label="Channel 1")
        plt.plot(X[1], label="Channel 2")
        plt.xlabel("Sample Index")
        plt.ylabel("Amplitude")
        plt.legend()

        plt.subplot(2, 1, 2)
        plt.title(f"Class {class_index + 1} - Clean Signal")
        plt.plot(sig[0], label="Channel 1")
        plt.plot(sig[1], label="Channel 2")
        plt.xlabel("Sample Index")
        plt.ylabel("Amplitude")
        plt.legend()

        plt.tight_layout()
        plt.show()
        
    X, y, X_test, y_test = create_calibration_test_segments(
        X1,
        X2,
        X3,
        sfreq,
        trial_duration,
        calibration_trials_per_class,
    )

    calibration_scores = extract_cca_features(
        X, sfreq, class_freqs, n_harmonics
    )
    test_scores = extract_cca_features(
        X_test, sfreq, class_freqs, n_harmonics
    )

    print(
        f"With calibration: {len(y)} trials "
        f"({calibration_trials_per_class} per class)"
    )
    print(f"Testing: {len(y_test)} later trials ({test_trials_per_class} per class)")

    evaluate_direct_cca(test_scores, y_test)
    train_and_evaluate(
        calibration_scores,
        y,
        test_scores,
        y_test,
        title="CCA features + calibrated SVM",
    )

if __name__ == "__main__":
    main()