from pathlib import Path
import json

import torch

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.distilbert_model.config import MAX_LENGTH


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "model" / "distilbert" / "seed_42" / "run_01" / "checkpoint"

model = None
tokenizer = None
serving_dict = None

def load_sentiment_model() -> None:
    """Load the local DistilBERT model, tokenizer, and serving metadata."""
    global model, tokenizer, serving_dict

    if not CHECKPOINT_PATH.is_dir():
        raise FileNotFoundError(
            f"DistilBERT checkpoint directory not found at {CHECKPOINT_PATH}."
        )

    serving_path = CHECKPOINT_PATH.parent / "serving.json"
    with serving_path.open(encoding="utf-8") as metadata_file:
        loaded_metadata = json.load(metadata_file)

    if not isinstance(loaded_metadata, dict) or not all(
        isinstance(loaded_metadata.get(field), str)
        for field in ("model_id", "model_version")
    ):
        raise ValueError(
            f"Serving metadata at {serving_path} must contain "
            "string fields 'model_id' and 'model_version'."
        )

    loaded_tokenizer = AutoTokenizer.from_pretrained(
        CHECKPOINT_PATH,
        local_files_only=True,
    )
    loaded_model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT_PATH,
        local_files_only=True,
    )
    loaded_model.eval()

    tokenizer = loaded_tokenizer
    model = loaded_model
    serving_dict = loaded_metadata


def predict_sentiment(text: str) -> dict[str, str | float]:
    """Predict sentiment for one text and return its positive probability and model metadata."""
    if model is None:
        raise RuntimeError("Model is not loaded.")
    if tokenizer is None:
        raise RuntimeError("Tokenizer is not loaded.")
    if serving_dict is None:
        raise RuntimeError("Metadata is missing.")

    model_inputs = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    with torch.inference_mode():
        logits = model(**model_inputs).logits
        positive_probability = torch.softmax(logits, dim=-1)[0, 1].item()

    label = "positive" if positive_probability >= 0.5 else "negative"

    return {
        "prediction": label,
        "positive_probability": positive_probability,
        "model_id": serving_dict["model_id"],
        "model_version": serving_dict["model_version"],
    }
