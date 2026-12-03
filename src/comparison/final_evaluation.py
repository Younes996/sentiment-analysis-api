
import json
from pathlib import Path
import argparse

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.sentiment_model.evaluation import load_bilstm_checkpoint, predict_positive_scores
from src.sentiment_model.config import TEST_PATH
from src.distilbert_model.data import encode_batch

from src.comparison.metrics import (
    predict_binary_labels,
    compute_binary_confusion_matrix,
    summarize_binary_metrics
)


def load_test_reviews(test_path: Path) -> pd.DataFrame:
    """Load test reviews in CSV order and validate their IDs, texts, and binary labels."""
    test_df = pd.read_csv(test_path)

    cols = set(test_df.columns)
    required_cols = {"review_id", "text", "label"}
    if not required_cols <= cols:
        missing = sorted(required_cols - cols)
        raise ValueError(f"Missing required columns: {missing}")

    if test_df[["review_id", "text", "label"]].isna().any().any():
        raise ValueError("Test reviews must contain an ID, text, and label.")

    if not test_df["review_id"].is_unique:
        raise ValueError("Column 'review_id' must contain unique values.")

    if not test_df["label"].isin([0, 1]).all():
        raise ValueError("Column 'label' must contain only 0 and 1.")

    return test_df


def build_prediction_table(
    reviews: pd.DataFrame,
    predicted_labels: list[int],
    positive_scores: list[float],
) -> pd.DataFrame:
    """Return one row per review with its ID, true label, predicted label, and positive score."""
    if not (len(predicted_labels)==len(reviews) == len(positive_scores)):
        raise ValueError("Predictions and scores must match the number of reviews.")

    prediction_table = reviews[["review_id", "label"]].rename(columns={"label": "true_label"})
    prediction_table["predicted_label"] = predicted_labels
    prediction_table["positive_score"] = positive_scores

    return prediction_table


def predict_bilstm_reviews(
    checkpoint_path: Path,
    reviews: pd.DataFrame,
) -> pd.DataFrame:
    """Return BiLSTM labels and positive-class scores for reviews in their original order."""
    model = load_bilstm_checkpoint(checkpoint_path)
    texts = reviews["text"].tolist()

    print("Starting BiLSTM predictions...", flush=True)

    positive_scores = predict_positive_scores(model, texts)
    predicted_labels = predict_binary_labels(positive_scores)

    return build_prediction_table(reviews, predicted_labels, positive_scores)


def predict_distilbert_reviews(
    checkpoint_dir: Path,
    reviews: pd.DataFrame,
    batch_size: int = 2,
) -> pd.DataFrame:
    """Return DistilBERT labels and positive-class scores for reviews in their original order."""
    if batch_size <= 0:
        raise ValueError("Batch size should be a positive integer.")

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_dir,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir,
        local_files_only=True
    )
    model.eval()

    print("Starting DistilBERT predictions...", flush=True)

    predicted_labels = []
    positive_scores = []
    with torch.inference_mode():
        for start in range(0, len(reviews), batch_size):
            batch_examples = reviews.iloc[start:start + batch_size]
            batch_inputs, _ = encode_batch(tokenizer, batch_examples)
            logits = model(**batch_inputs).logits

            predicted_labels.extend(logits.argmax(dim=1).tolist())
            positive_scores.extend(torch.softmax(logits, dim=1)[:, 1].tolist())

            processed_reviews = len(predicted_labels)
            if processed_reviews % 500 == 0 or processed_reviews == len(reviews):
                print(f"DistilBERT: {processed_reviews:,}/{len(reviews):,} reviews", flush=True)

    return build_prediction_table(reviews, predicted_labels, positive_scores)


def summarize_predictions(
    predictions: pd.DataFrame,
) -> dict[str, int | float | list[list[int]]]:
    """Return the review count, confusion matrix, and binary classification metrics."""
    true_labels = predictions["true_label"].tolist()
    predicted_labels = predictions["predicted_label"].tolist()
    confusion_matrix = compute_binary_confusion_matrix(true_labels, predicted_labels)

    metrics = summarize_binary_metrics(confusion_matrix)
    test_result = {"test_size": len(true_labels)} | metrics | {"confusion_matrix": confusion_matrix}

    return test_result


def save_model_results(
    predictions: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Save a model's per-review predictions and classification metrics in a new directory."""
    test_result = summarize_predictions(predictions)

    results_dir.mkdir(parents=True, exist_ok=False)

    predictions.to_csv(results_dir / "predictions.csv", index=False)
    with open(results_dir / "metrics.json", mode="w", encoding="utf-8") as metrics_file:
        json.dump(test_result, metrics_file, indent=2)


def run_final_evaluation(
    test_path: Path,
    bilstm_checkpoint_path: Path,
    distilbert_checkpoint_dir: Path,
    results_dir: Path,
) -> None:
    """Evaluate both reference checkpoints on the same IMDb test reviews and save their results."""
    if results_dir.exists():
        raise FileExistsError(f"Results directory already exists: {results_dir}")

    test_df = load_test_reviews(test_path)
    if len(test_df) != 25000:
        raise ValueError(f"Test set must contain exactly 25,000 reviews, got {len(test_df)}.")

    bilstm_predictions = predict_bilstm_reviews(bilstm_checkpoint_path, test_df)
    distilbert_predictions = predict_distilbert_reviews(distilbert_checkpoint_dir, test_df)

    save_model_results(bilstm_predictions, results_dir / "bilstm")
    save_model_results(distilbert_predictions, results_dir / "distilbert")


def main() -> None:
    """Run the final IMDb test comparison for the two reference checkpoints."""
    parser = argparse.ArgumentParser(
        description="Run the final IMDb test comparison for the two reference checkpoints."
    )
    parser.add_argument(
        "bilstm_checkpoint_path",
        type=Path,
        help="Path to the saved BiLSTM checkpoint (.keras file).",
    )
    parser.add_argument(
        "distilbert_checkpoint_dir",
        type=Path,
        help="Path to the saved DistilBERT model and tokenizer directory.",
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Path to a new directory for the final evaluation results.",
    )
    args = parser.parse_args()

    run_final_evaluation(
        TEST_PATH,
        args.bilstm_checkpoint_path,
        args.distilbert_checkpoint_dir,
        args.results_dir
    )


if __name__ == "__main__":
    main()