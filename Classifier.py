import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from features import segment_data


def create_calibration_test_segments(X1, X2, X3, sfreq, trial_duration, calibration_trials_per_class):
    """Use each class's earlier epochs for calibration and later epochs for testing.
    shape of X1, X2, X3: (n_channels, n_samples)
    """
    class_epochs = [
        segment_data(signal, sfreq, trial_duration)
        for signal in (X1, X2, X3)
    ]
    if calibration_trials_per_class < 1:
        raise ValueError("calibration_trials_per_class must be positive")
    if any(len(epochs) <= calibration_trials_per_class for epochs in class_epochs):
        raise ValueError("Each class needs at least one test epoch after calibration")

    X_calibration = np.concatenate([
        epochs[:calibration_trials_per_class] for epochs in class_epochs
    ])
    y_calibration = np.concatenate([
        np.full(calibration_trials_per_class, class_index, dtype=int)
        for class_index in range(len(class_epochs))
    ])
    X_test = np.concatenate([
        epochs[calibration_trials_per_class:] for epochs in class_epochs
    ])
    y_test = np.concatenate([
        np.full(len(epochs) - calibration_trials_per_class, class_index, dtype=int)
        for class_index, epochs in enumerate(class_epochs)
    ])
    return X_calibration, y_calibration, X_test, y_test


def _report_predictions(y_test, y_pred, title):
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    print(f"{title} - Accuracy: {accuracy:.4f}")
    print(f"{title} - Confusion Matrix:\n{matrix}")
    return accuracy, matrix


def evaluate_direct_cca(cca_scores, y_test, title="Direct CCA"):
    """Classify each epoch using the largest CCA reference correlation."""
    return _report_predictions(y_test, np.argmax(cca_scores, axis=1), title)


def train_and_evaluate(X_train, y_train, X_test, y_test, title, random_state=42069):
    """Train an RBF-SVM on calibration features and evaluate held-out trials."""
    classifier = make_pipeline(
        StandardScaler(), #scaling to unit variance and zero mean, is good for SVMs using RBF kernel
        SVC(kernel="rbf"),
    )
    classifier.fit(X_train, y_train)
    return _report_predictions(y_test, classifier.predict(X_test), title)
