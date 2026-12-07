import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app


class TestPredictionEndpoint(unittest.TestCase):

    def test_rejects_blank_text_before_prediction(self):
        with patch("app.main.load_sentiment_model"):
            with TestClient(app) as client:
                with patch("app.main.predict_sentiment") as mocked_predict:
                    response = client.post(
                        "/predict",
                        json={"text": "   "},
                    )

        self.assertEqual(response.status_code, 422)
        mocked_predict.assert_not_called()

    def test_returns_positive_probability_for_both_labels(self):
        """Verify the HTTP response includes the positive-class probability for either label."""
        expected_pos = {
            "prediction": "positive",
            "positive_probability": 0.9,
            "model_id": "distilbert",
            "model_version": "seed_42/run_01"
        }
        expected_neg = {
            "prediction": "negative",
            "positive_probability": 0.19,
            "model_id": "distilbert",
            "model_version": "seed_42/run_01"
        }

        with patch("app.main.load_sentiment_model"):
            with TestClient(app) as client:
                with patch(
                    "app.main.predict_sentiment",
                    return_value=expected_pos,
                ) as mocked_predict_pos:
                    response_pos = client.post(
                        "/predict",
                        json={"text": "Great movie!"},
                    )

                with patch(
                        "app.main.predict_sentiment",
                        return_value=expected_neg,
                    ) as mocked_predict_neg:
                        response_neg = client.post(
                            "/predict",
                            json={"text": "Terrible movie!"},
                        )

        self.assertEqual(response_pos.status_code, 200)
        self.assertEqual(response_pos.json(), expected_pos)

        self.assertEqual(response_neg.status_code, 200)
        self.assertEqual(response_neg.json(), expected_neg)

        mocked_predict_pos.assert_called_once_with("Great movie!")
        mocked_predict_neg.assert_called_once_with("Terrible movie!")
