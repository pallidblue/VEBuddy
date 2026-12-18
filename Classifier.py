import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix



def split_recorded_data(features, labels, block_numbers, test_blocks):
    """Split recorded trials by block, keeping each block wholly in one set."""
    features = np.asarray(features)
    labels = np.asarray(labels)
    block_numbers = np.asarray(block_numbers)
    test_blocks = np.asarray(tuple(test_blocks))

    if features.ndim != 2:
        raise ValueError("features must have shape (trials, features)")
    if not (len(features) == len(labels) == len(block_numbers)):
        raise ValueError("features, labels, and block_numbers must have equal lengths")
    if test_blocks.size == 0:
        raise ValueError("At least one test block is required")

    test_mask = np.isin(block_numbers, test_blocks)
    if not test_mask.any() or test_mask.all():
        raise ValueError("The selected test blocks must leave trials in both sets")

    all_labels = np.unique(labels)
    if not np.array_equal(np.unique(labels[~test_mask]), all_labels):
        raise ValueError("The training blocks do not contain every class")
    if not np.array_equal(np.unique(labels[test_mask]), all_labels):
        raise ValueError("The test blocks do not contain every class")

    return (
        features[~test_mask],
        labels[~test_mask],
        features[test_mask],
        labels[test_mask],
    )


def _report_predictions(y_test, y_pred, title):
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)

    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    n_classes = len(np.unique(y_test))
    n_correct = int((y_pred == y_test).sum())
    p_value = binomtest(
        n_correct, len(y_test), p=1 / n_classes, alternative="greater"
    ).pvalue

    print(f"{title} - Accuracy: {accuracy:.4f} ({n_correct}/{len(y_test)})")
    print(f"{title} - p-value vs chance: {p_value:.4f}")
    print(f"{title} - Confusion Matrix:\n{matrix}")
    return accuracy, matrix
    

def evaluate_direct_cca(cca_scores, y_test, title="Direct CCA"):
    """Classify each epoch using the largest CCA reference correlation."""
    return _report_predictions(y_test, np.argmax(cca_scores, axis=1), title)


def train_and_evaluate(X_train, y_train, X_test, y_test, title):
    """Train an RBF-SVM on calibration features and evaluate held-out trials."""
    #classifier = make_pipeline(
    #    StandardScaler(), #scaling to unit variance and zero mean, is good for SVMs using RBF kernel
       # SVC(kernel="rbf"),
    #)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    classifier.fit(X_train, y_train)
    return _report_predictions(y_test, classifier.predict(X_test), title)

def cross_validate_blocks(features, labels, block_numbers, title):
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    predictions = cross_val_predict(
        classifier, features, labels,
        groups=block_numbers, cv=LeaveOneGroupOut(),
    )
    
    return _report_predictions(labels, predictions, title)