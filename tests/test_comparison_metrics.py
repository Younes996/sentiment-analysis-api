import unittest

from src.comparison.metrics import (
    compute_f1,
    compute_positive_precision,
    compute_positive_recall,
    predict_binary_labels,
    compute_binary_confusion_matrix,
    summarize_binary_metrics
)


class TestComparisonMetrics(unittest.TestCase):

    def test_compute_f1_with_nonzero_precision_and_recall(self) -> None:
        self.assertAlmostEqual(compute_f1(7 / 9, 7 / 10), 14 / 19)

    def test_compute_f1_with_zero_precision_and_recall(self) -> None:
        self.assertEqual(compute_f1(0.0, 0.0), 0.0)

    def test_compute_positive_precision_with_nonzero_true_positives_and_false_positives(self) -> None:
        self.assertAlmostEqual(compute_positive_precision(7, 2), 7 / 9)

    def test_compute_positive_precision_with_zero_true_positives_and_false_positives(self) -> None:
        self.assertEqual(compute_positive_precision(0, 0), 0.0)

    def test_compute_positive_recall_with_actual_positives(self) -> None:
        self.assertAlmostEqual(compute_positive_recall(7, 3), 0.7)

    def test_compute_positive_recall_without_actual_positives(self) -> None:
        self.assertEqual(compute_positive_recall(0, 0), 0.0)

    def test_predict_binary_labels(self) -> None:
        self.assertEqual(predict_binary_labels([0.49, 0.50, 0.51]), [0, 1, 1])

    def test_compute_binary_confusion_matrix(self) -> None:
        self.assertEqual(
            compute_binary_confusion_matrix([0, 0, 1, 1, 1], [0, 1, 0, 1, 1]),
            [[1, 1], [1, 2]]
            )
        self.assertEqual(
            compute_binary_confusion_matrix([0, 0, 1], [1, 1, 1]),
            [[0, 2], [0, 1]]
            )

    def test_compute_binary_confusion_matrix_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            compute_binary_confusion_matrix([0, 1], [0])

    def test_compute_binary_confusion_matrix_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            compute_binary_confusion_matrix([0, 1], [0, -1])

    def test_summarize_binary_metrics(self) -> None:
        expected = {
            "accuracy": 0.75,
            "precision": 7 / 9,
            "recall": 0.7,
            "f1_score": 14 / 19,
        }
        result = summarize_binary_metrics([[8, 2], [3, 7]])
        self.assertEqual(result.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value)

    def test_summarize_binary_metrics_zero_precision_recall_and_f1(self) -> None:
        expected = {
            "accuracy": 4 / 6,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0
        }
        result = summarize_binary_metrics([[4, 0], [2, 0]])
        self.assertEqual(result.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value)

    def test_summarize_binary_metrics_empty_confusion_matrix(self) -> None:
        with self.assertRaises(ValueError):
            summarize_binary_metrics([[0, 0], [0, 0]])
