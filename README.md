# Sentiment Analysis API

An end-to-end NLP project for binary sentiment classification on IMDb movie reviews, built with **TensorFlow** and exposed through a **FastAPI** REST API.

The project includes:
- a custom text preprocessing pipeline,
- a deep learning model based on **TextVectorization + Embedding + BiLSTM**,
- model serving with FastAPI,
- a clean modular structure ready for future improvements such as **Streamlit UI** and **Docker**.


---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [Installation](#installation)
- [Train the Model](#train-the-model)
- [Run the API](#run-the-api)
- [API Documentation](#api-documentation)
- [Example Request](#example-request)
- [Example Response](#example-response)
- [Notes on Model Loading](#notes-on-model-loading)
- [Tests](#tests)
- [Future Improvements](#future-improvements)


---

## Overview

This project performs **binary sentiment analysis** on movie reviews.
Given a raw text review, the model predicts whether the sentiment is **positive** or **negative**.

It was designed as a complete mini production-style NLP project with:
- model training in TensorFlow,
- reusable preprocessing logic,
- model serialization,
- and serving through a FastAPI API.

---

## Features

- Binary sentiment classification on **IMDb** reviews
- Deep learning pipeline built with **TensorFlow / Keras**
- Custom text cleaning with a reusable `custom_standardization` function
- `TextVectorization` integrated into the model pipeline
- **Bidirectional LSTM** for contextual sequence learning
- Frozen train and validation partitions for reproducible experiments
- **EarlyStopping** based on validation loss
- FastAPI inference service
- Architecture image included for documentation
- Project structure ready for **Streamlit** and **Docker**

---

## Tech Stack

- Python
- TensorFlow
- FastAPI
- Uvicorn
- Scikit-learn
- pandas
- NumPy

---

## Project Structure

```text
sentiment-analysis-api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   └── predict.py
├── src/
│   ├── __init__.py
│   └── sentiment_model/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── architecture.py
│       ├── training.py
│       └── evaluation.py
├── model/
│   ├── sentiment_model.keras
│   └── model_architecture.png
├── data/
│   ├── build_imdb_csv.py
│   ├── audit_imdb_duplicates.py
│   ├── imdb_partitions.csv
│   ├── imdb_train.csv
│   ├── imdb_test.csv
│   └── aclImdb/
├── notebooks/
├── README.md
├── requirements.txt
└── .gitignore
```

The raw IMDb dataset, review exports, and trained model files are kept locally. The partition manifest is tracked in Git.

---

## Dataset

The model is trained on the **IMDb Large Movie Review Dataset** for binary sentiment classification.

### Official Dataset Source

The official dataset source used in this project is the **Large Movie Review Dataset** published by Stanford:

- [Official dataset page](https://ai.stanford.edu/~amaas/data/sentiment/)

### Prepare the local exports

Extract the Stanford dataset under `data/aclImdb/`, then run this command from the project root:

```bash
python data/build_imdb_csv.py
```

The script generates `data/imdb_train.csv` and `data/imdb_test.csv` with the following format:

```csv
text,label,review_id
"This movie was amazing",1,train/pos/42_9.txt
```

The label is `1` for positive reviews and `0` for negative reviews. The `review_id` is the source file path relative to `aclImdb/`, so it stays stable if the dataset is moved or the CSV rows are reordered.

### Frozen partitions and duplicate audit

The tracked file `data/imdb_partitions.csv` contains one `review_id,partition` pair per retained review. The BiLSTM joins these assignments to the official training export by `review_id`. DistilBERT uses the same frozen assignments.

| Partition | Reviews |
| --- | ---: |
| Train | 19,824 |
| Validation | 4,957 |
| Official test | 25,000 |

The audit groups exact matches using SHA-256 fingerprints of the exported review text. It removes 123 reviews from the official training pool because their texts also appear in the official test set. For the remaining training pool, it keeps the lexicographically smallest ID per text, removing 96 additional copies. It then sorts by ID and creates a stratified 20% validation split with seed `42`. The final audit found zero exact duplicate groups across partitions and zero within train or validation. The official test set is preserved in full.

Use the tracked manifest for normal training. To regenerate it from the local exports, run `python data/audit_imdb_duplicates.py` from the project root. This command overwrites `data/imdb_partitions.csv` after the audit passes.

---

## Model Architecture

The model is built as an end-to-end TensorFlow pipeline that takes **raw text** as input and outputs a **binary sentiment probability**.

### Architecture Overview

- **InputLayer**: receives raw text as strings
- **TextVectorization**: converts text into integer token sequences of fixed length
- **Embedding**: maps tokens to dense vector representations
- **Bidirectional LSTM**: captures context from both directions
- **Dense + ReLU**: learns higher-level features
- **Dropout**: reduces overfitting
- **Dense + Sigmoid**: outputs a probability between `0` and `1`

### Model Diagram

![Model Architecture](model/model_architecture.png)

### Padding and Masking

The embedding layer uses:

```python
mask_zero=True
```

This allows the model to ignore padding tokens added after vectorization.
As a result, padded values do not interfere with sequence learning inside the LSTM.

### Input / Output

- **Input**: raw text review
- **Output**: probability between `0` and `1`
  - close to `1` → positive sentiment
  - close to `0` → negative sentiment

### Architecture Plot Generation

The PNG architecture file is generated with:

```python
tf.keras.utils.plot_model(...)
```

On Windows, **Graphviz** must be installed separately and added to the system `PATH`.

Check installation with:

```bash
dot -V
```

If Graphviz is not installed, training still works normally, but the architecture image will not be generated.

---

## Training Configuration

The training pipeline includes:
- TensorFlow `tf.data.Dataset`
- frozen train and validation assignments loaded by review ID
- custom text preprocessing
- model checkpointing through `.keras` serialization
- `EarlyStopping` to reduce overfitting

Main ideas used in training:
- raw text is cleaned through `custom_standardization`
- text is vectorized inside the model pipeline
- the final classifier predicts a sentiment score with sigmoid activation

---

## Results

### BiLSTM baseline

The BiLSTM baseline was trained on 19,824 IMDb reviews and evaluated on 4,957 validation reviews using the frozen partitions. It used seed `42`, Python 3.12.6, and TensorFlow 2.21.0. The reference artifacts are stored locally in `model/bilstm/seed_42/run_01/`.

| Epoch | Validation Loss | Validation Accuracy |
|---|---:|---:|
| 1 (selected) | 0.3899 | 82.95% |
| 2 | 0.4074 | 83.86% |
| 3 | 0.4847 | 85.56% |

Early stopping monitored validation loss with a patience of two epochs. Training stopped after epoch 3 and restored the weights from epoch 1, which had the lowest validation loss. The saved model achieved 90.45% training accuracy and 82.95% validation accuracy. The highest validation accuracy observed during training was 85.56% at epoch 3.

The official IMDb test split was held out during model selection and used for
the final comparison.

### DistilBERT experiments

All DistilBERT experiments used the same frozen IMDb partitions: 19,824
training reviews and 4,957 validation reviews. They used
`distilbert/distilbert-base-uncased`, seed 42, a batch size of 2, and a
maximum sequence length of 256 tokens.

| Run | Training strategy | Epochs | Validation accuracy | Positive-class F1 |
| --- | --- | ---: | ---: | ---: |
| `run_01` | Full fine-tuning | 1 | 89.31% | 89.65% |
| `run_02_head_only` | Classification head only | 1 | 82.75% | 83.39% |
| `run_03_head_only_3epochs` | Classification head only | 3 | 84.28% | 84.83% |

`run_01` achieved the strongest validation result. Its positive-class
precision was 87.20% and its positive-class recall was 92.25%.

Freezing the DistilBERT encoder made training substantially faster, but the
head-only variants remained below full fine-tuning on the validation set. The
three-epoch head-only run improved over the one-epoch head-only run, with
validation loss decreasing from 0.39157 to 0.36716.

| Run | Training accuracy | Validation accuracy | Accuracy gap | Training time |
| --- | ---: | ---: | ---: | --- |
| `run_01` | 95.21% | 89.31% | 5.90 points | 8 h 38 min 48 s |
| `run_02_head_only` | 83.63% | 82.75% | 0.88 points | 2 h 19 min 33 s |
| `run_03_head_only_3epochs` | 84.90% | 84.28% | 0.61 points | 6 h 01 min 13 s |

The full fine-tuning run has a larger training-validation gap, so it should be
monitored for overfitting. However, it remains the selected checkpoint because
it provides the best validation accuracy and F1 score.

Run artifacts are stored under `model/distilbert/seed_42/<run-name>/`. The
official IMDb test split was held out during model selection and used for the
final comparison.

### Latency benchmark

Both seed-42 checkpoints were benchmarked on the same Intel Core i5-4310U CPU. Each model processed the same 5 warm-up reviews and 100 timed reviews from the frozen IMDb validation split, in the same order. The sample was drawn with `random_state=42`.

Each timed call processed one raw review and returned a positive-class score. Timing includes preprocessing and inference. Model and tokenizer loading and warm-up are excluded. The BiLSTM uses Keras `model.predict()`, and DistilBERT uses a PyTorch forward pass in inference mode. The p95 uses the nearest-rank method.

| Model | Median latency | p95 latency |
|---|---:|---:|
| BiLSTM | 93.12 ms | 180.67 ms |
| DistilBERT | 283.65 ms | 623.21 ms |

Run from the repository root with both local checkpoints available:

```powershell
python -m src.comparison.latency model/bilstm/seed_42/run_01/sentiment_model.keras model/distilbert/seed_42/run_01/checkpoint
```

### Model comparison

The table compares the two reference checkpoints trained with seed 42.

| Metric | BiLSTM | Fine-tuned DistilBERT |
|---|---:|---:|
| Validation accuracy | 82.95% | 89.31% |
| Validation positive-class F1 | 81.70% | 89.65% |
| Saved artifact size | 16.09 MiB | 256.10 MiB |
| Warm CPU latency, median / p95 | 93.12 / 180.67 ms | 283.65 / 623.21 ms |
| Recorded training time | About 12 min for 3 epochs | About 8 h 39 min for 1 epoch |

DistilBERT gained 7.95 percentage points in positive-class F1 on the frozen
IMDb validation split. The BiLSTM used less disk space and had lower median
and p95 latency in this CPU benchmark. The DistilBERT artifact size includes
its tokenizer and configuration.

The training timings cover different stages. The BiLSTM timing includes
validation after each epoch. The DistilBERT timing also includes model
loading and checkpoint saving. These figures give an approximate view of
training cost. Variation across training seeds was not measured. The official
IMDb test split was used for the final comparison after both checkpoints had
been selected on the validation split.

### Official IMDb test results

The two seed-42 reference checkpoints were selected using the frozen validation
split and then evaluated on the same 25,000 reviews from the official IMDb test
split. The BiLSTM predicted positive when its score was at least 0.5. DistilBERT
selected the class with the highest logit.

| Metric | BiLSTM | Fine-tuned DistilBERT |
|---|---:|---:|
| Accuracy | 82.13% | 90.18% |
| Positive-class precision | 88.91% | 88.16% |
| Positive-class recall | 73.41% | 92.82% |
| Positive-class F1 | 80.42% | 90.43% |

DistilBERT achieved a 10.01 percentage-point gain in positive-class F1.
It missed 898 positive reviews versus 3,324 for the BiLSTM, while producing
1,558 false positives versus 1,144. The BiLSTM had a smaller saved artifact
and lower warm CPU latency in the benchmark above.

---

## Installation

Run these commands from the project root:

```bash
python -m venv venv
```

Activate the virtual environment using the command for your terminal:

**Windows — PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows — Git Bash**

```bash
source venv/Scripts/activate
```

**macOS / Linux — Bash or Zsh**

```bash
source venv/bin/activate
```

Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

---

## Train the Model

### Train the BiLSTM

Prepare the [local IMDb exports](#prepare-the-local-exports), activate the virtual environment, and run the commands from the project root. Commit the training code before a baseline run so the Git commit recorded in `config.json` identifies the code used.

Run the baseline with the default run name:

```bash
python -m src.sentiment_model.training
```

The default command writes to `model/bilstm/seed_42/run_01/`. For a new experiment, choose a fresh run name that describes the change. For example, after configuring a variant with a sequence length of 300 tokens:

```bash
python -c "from src.sentiment_model.training import main; main('run_01_seq300')"
```

The run name identifies the output directory. The training settings are recorded in `config.json`. The script stops before training if the target directory already exists.

Each run writes:

- `config.json` with the seed, hyperparameters, Python and TensorFlow versions, Git commit, and SHA-256 hashes of the two input CSV files.
- `history.json` with training and validation loss and accuracy for each completed epoch.
- `sentiment_model.keras` with the restored weights from the epoch with the lowest validation loss.
- `model_architecture.png` when Graphviz is available.

Keep the baseline run directory as the reference for later experiments. Give each variant a fresh name beginning with `run_`, such as `run_01_seq300`, and record the setting or preprocessing change alongside its validation results.

The script loads the frozen training and validation partitions. The official
test split was evaluated separately in the final comparison.

### Train and evaluate DistilBERT

Prepare the local IMDb exports as described in the Dataset section. With the
project virtual environment in `venv/`, install the CPU build of PyTorch and the
DistilBERT dependencies:

```bash
./venv/Scripts/python.exe -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
./venv/Scripts/python.exe -m pip install -r requirements-distilbert.txt
```

To reproduce the full fine-tuning settings of `run_01`, train for one epoch on
the frozen IMDb training split and validate on the full validation split:

```bash
./venv/Scripts/python.exe -m src.distilbert_model.training \
  --run-name run_01_repro --epochs 1 --batch-size 2 \
  --train-limit 19824 --val-limit 4957
```

To train only the classification head while keeping the DistilBERT encoder frozen,
add `--head-only`. For example, the three-epoch head-only experiment can be
reproduced with:

```bash
./venv/Scripts/python.exe -m src.distilbert_model.training \
  --run-name run_03_head_only_3epochs_repro --epochs 3 --batch-size 2 \
  --train-limit 19824 --val-limit 4957 --head-only
```

Choose an unused name for `--run-name`. The script saves the run configuration,
loss history, model, and tokenizer under `model/distilbert/seed_42/<run-name>/`.

Evaluate the saved checkpoint on the frozen validation split. Use the same run
name as in the training command:

```bash
./venv/Scripts/python.exe -m src.distilbert_model.evaluation \
  model/distilbert/seed_42/run_01_repro/checkpoint
```

The evaluation prints accuracy, positive-class precision, recall, F1, and the
confusion matrix. It also writes `validation_metrics.json` in the run directory.
The official IMDb test split was evaluated separately in the final comparison.

---

## Run the API

Run this command from the project root with the virtual environment activated.

The API loads the model from `model/sentiment_model.keras`. To serve the BiLSTM baseline, copy `model/bilstm/seed_42/run_01/sentiment_model.keras` to `model/sentiment_model.keras`. This replaces any model already stored at the destination.
If it is missing, complete the data preparation and training steps first.
Starting the API loads the saved model; it does not train it.

```text
uvicorn app.main:app --reload
```

Wait for `Application startup complete.`, then open:
http://127.0.0.1:8000/docs

The `--reload` option restarts the application when source files change during development.
Press `Ctrl+C` in the terminal to stop the server.

---

## API Documentation

FastAPI automatically generates interactive documentation at:

```text
http://127.0.0.1:8000/docs
```

---

## Example Request

Send a `POST` request to `/predict` with `Content-Type: application/json`.

The request body must contain a `text` field with a non-empty string.
Strings containing only whitespace are rejected.
Missing or invalid `text` values return HTTP `422`.

```json
{
  "text": "I really loved this movie. The acting was great and the story was moving."
}
```

---

## Example Response

An illustrative successful response (HTTP `200`):

```json
{
  "prediction": "positive",
  "score": 0.8214
}
```

- `prediction`: the selected class, either `positive` or `negative`.
- `score`: the model score for the selected class, rounded to four decimal places.

The model outputs a positive-class score `p`. The API selects `positive`
when `p >= 0.5`, otherwise `negative`. The returned score is `p` for a
positive prediction and `1 - p` for a negative prediction.

This score does not guarantee that the prediction is correct.

---

## Notes on Model Loading

The project uses a custom preprocessing function:

```python
custom_standardization
```

Because this function is part of the serialized TensorFlow pipeline, the model must be loaded with `custom_objects` in FastAPI:

```python
custom_objects={"custom_standardization": custom_standardization}
```

This ensures that inference uses the exact same preprocessing logic as training.

---

## Tests

From the project root, activate the virtual environment and install
the development dependencies:

```text
python -m pip install -r requirements-dev.txt
```

Run the automated tests:

```text
python -m unittest discover -s tests -v
```

The tests cover input validation, internal error handling, and HTTP
prediction endpoints with simulated predictions.

They do not require the saved model or a running Uvicorn server.
TensorFlow is still imported by the application during test discovery.

These tests do not evaluate the trained model's predictive quality.

---

## Future Improvements

- Improve performance through hyperparameter tuning
- Compare BiLSTM with GRU, CNN, and Transformer-based models
- Add a Streamlit frontend
- Containerize the application with Docker
- Deploy the API to Google Cloud Run
- Add automated tests for inference and API endpoints
