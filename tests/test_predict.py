import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import torch

from app.predict import predict_sentiment


import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from app.predict import predict_sentiment


class TestPredict(unittest.TestCase):
    def test_negative_prediction_preserves_positive_probability(self):
        """Verify that a negative prediction keeps the model's positive-class probability."""
        mocked_tokenizer = Mock(return_value={"input_ids": torch.tensor([[101, 102]])})
        mocked_model = Mock(
            return_value=SimpleNamespace(logits=torch.tensor([[0.0, -1.5]]))
        )
        metadata = {
            "model_id": "distilbert",
            "model_version": "seed_42/run_01",
        }

        with (
            patch("app.predict.tokenizer", mocked_tokenizer),
            patch("app.predict.model", mocked_model),
            patch("app.predict.serving_dict", metadata),
        ):
            result = predict_sentiment("Terrible movie!")

        self.assertEqual(result["prediction"], "negative")
        self.assertAlmostEqual(result["positive_probability"], 0.182426, places=6)
        self.assertEqual(result["model_id"], "distilbert")
        self.assertEqual(result["model_version"], "seed_42/run_01")
