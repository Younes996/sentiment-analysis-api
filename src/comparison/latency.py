from pathlib import Path
from collections.abc import Callable
from time import perf_counter
import argparse

from statistics import median
from math import ceil

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.distilbert_model.config import MAX_LENGTH


from src.sentiment_model.config import TRAIN_PATH, PARTITIONS_PATH
from src.sentiment_model.data import load_train_validation
from src.sentiment_model.evaluation import load_bilstm_checkpoint, predict_positive_scores

def select_latency_reviews() -> tuple[list[str], list[str]]:
    """Return 5 warm-up reviews and 100 timed reviews from the frozen IMDb validation split."""
    _, validation_df = load_train_validation(TRAIN_PATH, PARTITIONS_PATH)

    examples = validation_df.sample(n=105, random_state=42)
    reviews = examples['text'].tolist()

    warmup_reviews = reviews[:5]
    timed_reviews = reviews[5:]

    return warmup_reviews, timed_reviews


def measure_latencies(
    predict_score: Callable[[str], float],
    warmup_reviews: list[str],
    timed_reviews: list[str],
) -> list[float]:
    """Warm up the predictor, then return one latency in milliseconds per timed review."""
    for review in warmup_reviews:
        predict_score(review)

    latencies_ms = []
    for review in timed_reviews:
        start = perf_counter()
        predict_score(review)
        end = perf_counter()
        latency_ms = (end - start) * 1000
        latencies_ms.append(latency_ms)

    return latencies_ms

def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    """Return the median and nearest-rank 95th percentile latency in milliseconds."""
    if not latencies_ms:
        raise ValueError("The latencies list shouldn't be empty.")

    median_ms = median(latencies_ms)

    sorted_latencies = sorted(latencies_ms)
    p95_ms = sorted_latencies[ceil(0.95 * len(sorted_latencies)) - 1]

    summary = {
        "median_ms": median_ms,
        "p95_ms": p95_ms,
    }

    return summary

def benchmark_bilstm(
    checkpoint_path: Path,
    warmup_reviews: list[str],
    timed_reviews: list[str],
) -> dict[str, float]:
    """Measure warm BiLSTM latency from raw text to a positive-class score."""
    model = load_bilstm_checkpoint(checkpoint_path)

    def predict_score(review: str) -> float:
        """Return the BiLSTM positive-class score for one review."""
        positive_scores = predict_positive_scores(model, [review])
        return positive_scores[0]

    latencies_ms = measure_latencies(
        predict_score,
        warmup_reviews,
        timed_reviews
    )
    summary = summarize_latencies(latencies_ms)

    return summary


def benchmark_distilbert(
    checkpoint_dir: Path,
    warmup_reviews: list[str],
    timed_reviews: list[str],
) -> dict[str, float]:
    """Measure warm DistilBERT latency from raw text to a positive-class score."""
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_dir,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir,
        local_files_only=True
    )
    model.eval()

    def predict_score(review: str) -> float:
        """Return the DistilBERT positive-class score for one review."""
        model_inputs = tokenizer(
            [review],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**model_inputs).logits
            positive_probability = torch.softmax(logits, dim=-1)[0, 1].item()
        return positive_probability

    latencies_ms = measure_latencies(
        predict_score,
        warmup_reviews,
        timed_reviews
    )
    summary = summarize_latencies(latencies_ms)

    return summary


def main() -> None:
    """Compare warm BiLSTM and DistilBERT latency on the frozen IMDb validation split."""
    parser = argparse.ArgumentParser(
        description="Compare warm BiLSTM and DistilBERT inference latency on the frozen IMDb validation split."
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
    args = parser.parse_args()

    warmup_reviews, timed_reviews = select_latency_reviews()
    bilstm_summary = benchmark_bilstm(
        args.bilstm_checkpoint_path,
        warmup_reviews,
        timed_reviews
    )
    distilbert_summary = benchmark_distilbert(
        args.distilbert_checkpoint_dir,
        warmup_reviews,
        timed_reviews
    )

    print("Bilstm Model:")
    print(f"Median latency: {bilstm_summary["median_ms"]:.2f} ms")
    print(f"p95 latency: {bilstm_summary["p95_ms"]:.2f} ms\n")

    print("Distilbert Model:")
    print(f"Median latency: {distilbert_summary["median_ms"]:.2f} ms")
    print(f"p95 latency: {distilbert_summary["p95_ms"]:.2f} ms\n")


if __name__ == "__main__":
    main()




