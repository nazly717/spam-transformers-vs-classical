"""Accuracy, precision, recall and spam-class F1 (MVP-4, issue #8)."""
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_spam": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }
