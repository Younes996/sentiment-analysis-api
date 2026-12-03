import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import pandas as pd
import torch

from src.comparison.final_evaluation import (
    build_prediction_table,
    load_test_reviews,
    predict_bilstm_reviews,
    predict_distilbert_reviews,
    run_final_evaluation,
    summarize_predictions,
    save_model_results,
)


class TestLoadTestReviews(unittest.TestCase):
    def setUp(self) -> None:
        """Create an isolated directory for the fixture CSV."""
        temp_dir = self.enterContext(TemporaryDirectory())
        self.csv_path = Path(temp_dir) / "reviews.csv"

    def test_load_test_reviews_preserves_csv_order(self) -> None:
        self.csv_path.write_text(
            "review_id,text,label\nr3,Great film,1\nr1,Boring film,0\nr2,Good acting,1\n",
            encoding="utf-8",
        )

        reviews = load_test_reviews(self.csv_path)

        self.assertEqual(reviews["review_id"].tolist(), ["r3", "r1", "r2"])
        self.assertEqual(reviews["text"].tolist(), ["Great film", "Boring film", "Good acting"])
        self.assertEqual(reviews["label"].tolist(), [1, 0, 1])

    def test_load_test_reviews_rejects_duplicate_review_ids(self) -> None:
        self.csv_path.write_text(
            "review_id,text,label\nr1,Great film,1\nr1,Boring film,0\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "unique values"):
            load_test_reviews(self.csv_path)

    def test_load_test_reviews_rejects_missing_review_text(self) -> None:
        self.csv_path.write_text(
            "review_id,text,label\nr1,,1\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "must contain an ID, text, and label"):
            load_test_reviews(self.csv_path)


class TestBuildPredictionTable(unittest.TestCase):
    def test_build_prediction_table_preserves_review_alignment(self) -> None:
        reviews = pd.DataFrame(
            {
                "review_id": ["r3", "r1", "r2"],
                "text": ["Great film", "Boring film", "Good acting"],
                "label": [1, 0, 1],
            },
            index=[4, 9, 2],
        )

        result = build_prediction_table(reviews, [1, 1, 0], [0.9, 0.8, 0.2])

        expected = pd.DataFrame(
            {
                "review_id": ["r3", "r1", "r2"],
                "true_label": [1, 0, 1],
                "predicted_label": [1, 1, 0],
                "positive_score": [0.9, 0.8, 0.2],
            },
            index=[4, 9, 2],
        )
        pd.testing.assert_frame_equal(result, expected)
        self.assertEqual(reviews.columns.tolist(), ["review_id", "text", "label"])

    def test_build_prediction_table_rejects_mismatched_lengths(self) -> None:
        reviews = pd.DataFrame({"review_id": ["r1"], "text": ["Great film"], "label": [1]})

        for predicted_labels, positive_scores in (([], [0.9]), ([1], [])):
            with self.subTest(
                predicted_labels=predicted_labels,
                positive_scores=positive_scores,
            ):
                with self.assertRaisesRegex(ValueError, "must match the number of reviews"):
                    build_prediction_table(reviews, predicted_labels, positive_scores)


class TestPredictBilstmReviews(unittest.TestCase):
    def test_predict_bilstm_reviews_preserves_review_alignment(self) -> None:
        model = Mock()
        checkpoint_path = Path("sentiment_model.keras")
        texts = ["Great film", "Boring film", "Good acting"]
        reviews = pd.DataFrame(
            {
                "review_id": ["r3", "r1", "r2"],
                "text": texts,
                "label": [1, 0, 1],
            },
            index=[4, 9, 2],
        )
        expected = pd.DataFrame(
            {
                "review_id": ["r3", "r1", "r2"],
                "true_label": [1, 0, 1],
                "predicted_label": [0, 1, 1],
                "positive_score": [0.49, 0.50, 0.51],
            },
            index=[4, 9, 2],
        )
        with (
            patch(
                "src.comparison.final_evaluation.load_bilstm_checkpoint",
                return_value=model,
            ) as mock_load_checkpoint,
            patch(
                "src.comparison.final_evaluation.predict_positive_scores",
                return_value=[0.49, 0.50, 0.51],
            ) as mock_predict_positive_scores,
        ):
            result = predict_bilstm_reviews(checkpoint_path, reviews)

        pd.testing.assert_frame_equal(result, expected)
        mock_load_checkpoint.assert_called_once_with(checkpoint_path)
        mock_predict_positive_scores.assert_called_once_with(model, texts)


class TestPredictDistilbertReviews(unittest.TestCase):
    def test_predict_distilbert_reviews_preserves_order_across_batches(self) -> None:
        """Verify the final partial batch and the argmax tie rule."""
        checkpoint_dir = Path("checkpoint")
        reviews = pd.DataFrame(
            {
                "review_id": ["r3", "r1", "r2"],
                "text": ["Great film", "Boring film", "Good acting"],
                "label": [1, 0, 1],
            },
            index=[4, 9, 2],
        )
        tokenizer = Mock()
        model = Mock()
        model.side_effect = [
            SimpleNamespace(logits=torch.tensor([[0.0, 1.0], [0.0, 0.0]])),
            SimpleNamespace(logits=torch.tensor([[1.0, 0.0]])),
        ]
        with (
            patch(
                "src.comparison.final_evaluation.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ) as mock_load_tokenizer,
            patch(
                "src.comparison.final_evaluation.AutoModelForSequenceClassification.from_pretrained",
                return_value=model,
            ) as mock_load_model,
            patch(
                "src.comparison.final_evaluation.encode_batch",
                return_value=({}, None),
            ) as mock_encode_batch,
        ):
            result = predict_distilbert_reviews(checkpoint_dir, reviews, batch_size=2)

        mock_load_tokenizer.assert_called_once_with(checkpoint_dir, local_files_only=True)
        mock_load_model.assert_called_once_with(checkpoint_dir, local_files_only=True)
        model.eval.assert_called_once_with()
        self.assertEqual(model.call_count, 2)
        self.assertEqual(
            [call.args[1]["review_id"].tolist() for call in mock_encode_batch.call_args_list],
            [["r3", "r1"], ["r2"]],
        )
        expected = pd.DataFrame(
            {
                "review_id": ["r3", "r1", "r2"],
                "true_label": [1, 0, 1],
                "predicted_label": [1, 0, 0],
                "positive_score": [0.7310586, 0.5, 0.2689414],
            },
            index=[4, 9, 2],
        )
        pd.testing.assert_frame_equal(result, expected, atol=1e-7, rtol=0)


class TestSummarizePredictions(unittest.TestCase):
    def test_summarize_predictions_returns_counts_and_metrics(self) -> None:
        """Verify the counts and classification metrics for three predictions."""
        predictions = pd.DataFrame(
            {"true_label": [0, 0, 1], "predicted_label": [0, 1, 1]}
        )

        summary = summarize_predictions(predictions)

        self.assertEqual(summary["test_size"], 3)
        self.assertEqual(summary["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertAlmostEqual(summary["accuracy"], 2 / 3)
        self.assertAlmostEqual(summary["precision"], 0.5)
        self.assertAlmostEqual(summary["recall"], 1.0)
        self.assertAlmostEqual(summary["f1_score"], 2 / 3)


class TestSaveModelResults(unittest.TestCase):
    def test_save_model_results_writes_predictions_and_metrics(self) -> None:
        predictions = pd.DataFrame(
            {"true_label": [0, 0, 1], "predicted_label": [0, 1, 1]}
        )
        with TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir) / "bilstm"
            save_model_results(predictions, results_dir)

            self.assertTrue((results_dir / "predictions.csv").is_file())
            self.assertTrue((results_dir / "metrics.json").is_file())

            saved_predictions = pd.read_csv(results_dir / "predictions.csv")
            pd.testing.assert_frame_equal(saved_predictions, predictions)
            with (results_dir / "metrics.json").open("r", encoding="utf-8") as metrics_file:
                saved_metrics = json.load(metrics_file)
                self.assertEqual(saved_metrics["test_size"], 3)
                self.assertEqual(saved_metrics["confusion_matrix"], [[1, 1], [0, 1]])


    def test_save_model_results_rejects_existing_directory(self) -> None:
        predictions = pd.DataFrame(
            {"true_label": [0, 0, 1], "predicted_label": [0, 1, 1]}
        )
        with TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir)
            with self.assertRaises(FileExistsError):
                save_model_results(predictions, results_dir)


class TestRunFinalEvaluation(unittest.TestCase):
    def test_run_final_evaluation_uses_same_reviews_for_both_models(self) -> None:
        """Verify shared review input and separate result destinations."""
        test_path = Path("reviews.csv")
        bilstm_path = Path("model.keras")
        distilbert_dir = Path("checkpoint")
        reviews = pd.DataFrame(index=range(25_000))
        bilstm_predictions = Mock(name="bilstm_predictions")
        distilbert_predictions = Mock(name="distilbert_predictions")

        with (
            TemporaryDirectory() as temp_dir,
            patch("src.comparison.final_evaluation.load_test_reviews", return_value=reviews)
            as mock_load,
            patch(
                "src.comparison.final_evaluation.predict_bilstm_reviews",
                return_value=bilstm_predictions,
            ) as mock_bilstm,
            patch(
                "src.comparison.final_evaluation.predict_distilbert_reviews",
                return_value=distilbert_predictions,
            ) as mock_distilbert,
            patch("src.comparison.final_evaluation.save_model_results") as mock_save,
        ):
            results_dir = Path(temp_dir) / "results"
            run_final_evaluation(test_path, bilstm_path, distilbert_dir, results_dir)

        mock_load.assert_called_once_with(test_path)
        mock_bilstm.assert_called_once_with(bilstm_path, reviews)
        mock_distilbert.assert_called_once_with(distilbert_dir, reviews)
        self.assertEqual(
            mock_save.call_args_list,
            [
                call(bilstm_predictions, results_dir / "bilstm"),
                call(distilbert_predictions, results_dir / "distilbert"),
            ],
        )

    def test_run_final_evaluation_rejects_existing_output_directory(self) -> None:
        """Verify that an existing output directory stops evaluation before CSV loading."""
        with (
            TemporaryDirectory() as temp_dir,
            patch("src.comparison.final_evaluation.load_test_reviews") as mock_load,
        ):
            results_dir = Path(temp_dir) / "results"
            results_dir.mkdir()

            with self.assertRaisesRegex(FileExistsError, "Results directory already exists"):
                run_final_evaluation(
                    Path("reviews.csv"),
                    Path("model.keras"),
                    Path("checkpoint"),
                    results_dir,
                )

        mock_load.assert_not_called()

