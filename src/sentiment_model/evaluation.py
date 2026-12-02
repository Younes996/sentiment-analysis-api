from pathlib import Path
import json
import argparse

import tensorflow as tf

from src.sentiment_model.preprocessing import custom_standardization
from src.sentiment_model.config import TRAIN_PATH, PARTITIONS_PATH
from src.sentiment_model.data import load_train_validation

from src.comparison.metrics import (
    predict_binary_labels,
    compute_binary_confusion_matrix,
    summarize_binary_metrics
)


def evaluate_model(model, train_ds, val_ds):
    """Evaluate the model on train and validation datasets."""
    train_metrics = model.evaluate(train_ds, verbose=0, return_dict=True)
    val_metrics = model.evaluate(val_ds, verbose=0, return_dict=True)

    return {
        "train": train_metrics,
        "val": val_metrics,
    }


def summarize_best_validation(history):
    """Extract the best validation results from the training history."""
    best_epoch = min(
        range(len(history.history["val_loss"])),
        key=lambda i: history.history["val_loss"][i],
    ) + 1

    best_val_loss = min(history.history["val_loss"])
    best_val_accuracy = history.history["val_accuracy"][best_epoch - 1]

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
    }


def predict_positive_scores(model: tf.keras.Model, texts: list[str]) -> list[float]:
    """Return one positive-class score per input text."""
    if texts == []:
        return []
    input_texts = tf.constant([[text] for text in texts], dtype=tf.string)
    raw_predictions = model.predict(input_texts, verbose=0)
    prediction_values = raw_predictions[:, 0].tolist()

    return prediction_values


def evaluate_binary_classifier(
    model: tf.keras.Model,
    texts: list[str],
    true_labels: list[int]
) -> list[list[int]]:
    """Return the confusion matrix with true labels as rows and predicted labels as columns."""
    positive_scores = predict_positive_scores(model, texts)
    predicted_labels = predict_binary_labels(positive_scores)
    confusion_matrix = compute_binary_confusion_matrix(true_labels, predicted_labels)

    return confusion_matrix


def load_bilstm_checkpoint(checkpoint_path: Path) -> tf.keras.Model:
    """Load a saved BiLSTM checkpoint with its custom text preprocessing."""
    return tf.keras.models.load_model(
        checkpoint_path,
        custom_objects={"custom_standardization": custom_standardization},
    )

def evaluate_bilstm_validation(checkpoint_path: Path) -> dict[str, int | float | list[list[int]]]:
    """Return classification metrics for a BiLSTM checkpoint on the frozen IMDb validation split."""
    _, validation_df = load_train_validation(TRAIN_PATH, PARTITIONS_PATH)
    texts = validation_df["text"].tolist()
    true_labels = validation_df["label"].tolist()

    model = load_bilstm_checkpoint(checkpoint_path)

    confusion_matrix = evaluate_binary_classifier(model, texts, true_labels)
    metrics = summarize_binary_metrics(confusion_matrix)

    validation_result = {"validation_size": len(true_labels)} | metrics | {"confusion_matrix": confusion_matrix}

    return validation_result

def save_bilstm_validation_metrics(checkpoint_path: Path) -> Path:
    """Evaluate a BiLSTM checkpoint and save its validation metrics as JSON."""
    validation_result = evaluate_bilstm_validation(checkpoint_path)

    metrics_path = checkpoint_path.parent / "validation_metrics.json"
    with open(metrics_path, mode="x", encoding="utf-8") as metrics_file:
        json.dump(validation_result, metrics_file, indent=2)

    return metrics_path

def main() -> None:
    """Evaluate a local BiLSTM checkpoint on the frozen IMDb validation set."""
    parser = argparse.ArgumentParser(
        description="Evaluate a local BiLSTM checkpoint."
    )
    parser.add_argument(
        "checkpoint_path",
        type=Path,
        help="Path to the saved model.",
    )
    args = parser.parse_args()

    metrics_path = save_bilstm_validation_metrics(args.checkpoint_path)
    print(f"Validation metrics are saved in {metrics_path}")


if __name__ == "__main__":
    main()
