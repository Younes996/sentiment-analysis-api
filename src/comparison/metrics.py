def compute_f1(precision: float, recall: float) -> float:
    """Return the harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_positive_precision(true_positives: int, false_positives: int) -> float:
    """Return precision for the positive class."""
    if true_positives + false_positives == 0:
        return 0.0
    return true_positives / (true_positives + false_positives)


def compute_positive_recall(true_positives: int, false_negatives: int) -> float:
    """Return recall for the positive class."""
    if true_positives + false_negatives == 0:
        return 0.0
    return true_positives / (true_positives + false_negatives)


def predict_binary_labels(positive_scores: list[float]) -> list[int]:
    """Given a list of positive scores, return the corresponding list of labels."""
    return [int(score >= 0.5) for score in positive_scores]


def compute_binary_confusion_matrix(
    true_labels: list[int],
    predicted_labels: list[int]
) -> list[list[int]]:
    """Count predictions with true labels as rows and predicted labels as columns."""
    confusion_matrix = [[0, 0],
                        [0, 0]]
    for true_label, predicted_label in zip(true_labels, predicted_labels, strict=True):
        if true_label not in [0, 1] or predicted_label not in [0, 1]:
            raise ValueError("List elements must be either 0 or 1.")
        confusion_matrix[true_label][predicted_label] += 1
    return confusion_matrix

def summarize_binary_metrics(confusion_matrix: list[list[int]]) -> dict[str, float]:
    """Return accuracy and positive-class precision, recall, and F1 score from a 2x2 confusion matrix."""
    [[true_negatives, false_positives], [false_negatives, true_positives]] = confusion_matrix

    total_examples = true_negatives + false_positives + false_negatives + true_positives
    if total_examples == 0:
        raise ValueError("Confusion matrix cannot be empty (total count is zero).")

    accuracy = (true_negatives + true_positives) / total_examples
    precision = compute_positive_precision(true_positives, false_positives)
    recall = compute_positive_recall(true_positives, false_negatives)
    f1_score = compute_f1(precision, recall)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }

    return metrics