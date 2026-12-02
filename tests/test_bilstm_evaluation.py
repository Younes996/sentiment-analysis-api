import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.sentiment_model.evaluation import (
    predict_positive_scores,
    evaluate_binary_classifier
)

class TestBiLSTMEvaluation(unittest.TestCase):

    def test_predict_positive_scores_preserves_batch_order(self) -> None:
        model = Mock()
        model.predict.return_value = np.array([[0.49], [0.50], [0.51]])

        scores = predict_positive_scores(model, ["First", "Second", "Third"])
        self.assertEqual(scores, [0.49, 0.50, 0.51])

        model.predict.assert_called_once()
        input_tensor = model.predict.call_args.args[0]

        self.assertEqual(tuple(input_tensor.shape), (3, 1))
        self.assertEqual(
            input_tensor.numpy().tolist(),
            [[b"First"], [b"Second"], [b"Third"]],
        )

    def test_evaluate_binary_classifier(self) -> None:
        model = Mock()
        texts = ["First", "Second", "Third"]
        with patch(
            "src.sentiment_model.evaluation.predict_positive_scores",
            return_value=[0.49, 0.50, 0.51],
        ) as mock_predict_positive_scores:
            self.assertEqual(
                evaluate_binary_classifier(model, texts, [0, 0, 1]),
                [[1, 1], [0, 1]]
            )
            mock_predict_positive_scores.assert_called_once_with(model, texts)
