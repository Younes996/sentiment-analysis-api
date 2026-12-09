# Sentiment Analysis API

This project trains and compares two models for binary sentiment classification
on IMDb movie reviews: a BiLSTM built with TensorFlow/Keras and a fine-tuned
DistilBERT model built with PyTorch and Hugging Face Transformers. Both models
use the same frozen data splits. The comparison covers classification quality,
model size, and CPU inference latency.

The FastAPI service runs the fine-tuned DistilBERT checkpoint by default.
`POST /predict` accepts one text per request and returns the predicted label,
the probability of the positive class, and the model identifier and version.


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
- [Run the Streamlit Client](#run-the-streamlit-client)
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

The project includes data preparation, separate training and evaluation
pipelines for each model, and a FastAPI inference service.

---

## Features

- Binary sentiment classification on **IMDb** reviews
- BiLSTM training with **TensorFlow / Keras**
- DistilBERT fine-tuning with **PyTorch / Hugging Face Transformers**
- Custom text cleaning with a reusable `custom_standardization` function
- `TextVectorization` integrated into the model pipeline
- **Bidirectional LSTM** for contextual sequence learning
- Frozen train and validation partitions for reproducible experiments
- **EarlyStopping** based on validation loss
- FastAPI inference service running the selected DistilBERT checkpoint
- Architecture image included for documentation
- **Streamlit** client for submitting reviews to the FastAPI prediction endpoint.

---

## Tech Stack

- Python
- TensorFlow
- PyTorch
- Hugging Face Transformers
- FastAPI
- Uvicorn
- Pydantic
- Scikit-learn
- pandas
- NumPy

---

## Project Structure

```text
sentiment-analysis-api/
├── app/
│   ├── main.py
│   ├── predict.py
│   └── schemas.py
├── src/
│   ├── bilstm_model/              # Keras training, preprocessing, and evaluation
│   ├── distilbert_model/          # PyTorch training, tokenization, and evaluation
│   └── comparison/
│       ├── final_evaluation.py
│       ├── latency.py
│       └── metrics.py
├── tests/
│   ├── test_api.py
│   ├── test_bilstm_evaluation.py
│   ├── test_comparison_latency.py
│   ├── test_comparison_metrics.py
│   ├── test_final_evaluation.py
│   ├── test_predict.py
│   ├── test_prediction_errors.py
│   └── test_schemas.py
├── data/
│   ├── audit_imdb_duplicates.py
│   ├── build_imdb_csv.py
│   └── imdb_partitions.csv
├── model/                         # Local trained artifacts
│   ├── bilstm/seed_42/run_01/
│   └── distilbert/seed_42/run_01/
│       ├── checkpoint/
│       └── serving.json
├── requirements.txt
├── requirements-dev.txt
├── requirements-distilbert.txt
├── README.md
└── .gitignore
```

The raw IMDb dataset, generated review CSV files, and trained model artifacts
are stored locally. The frozen partition manifest is tracked in Git.

---

## Dataset

Both models are trained on the **IMDb Large Movie Review Dataset** for binary sentiment classification.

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

### BiLSTM

#### Input and preprocessing

The Keras model takes raw text as input. Its `TextVectorization` layer applies
`custom_standardization`, maps tokens to integer IDs, and produces a
fixed-length sequence. The embedding layer maps those IDs to dense vectors
and uses `mask_zero=True` so that the LSTM ignores padding tokens.

#### Encoder and classifier

A bidirectional LSTM reads the embedded sequence in both directions. Its
output passes through a dense layer with ReLU activation and a dropout layer.
The final dense layer has one output with sigmoid activation, which gives
the probability of the positive class.

#### Architecture diagram

The reference run saves the diagram locally at
`model/bilstm/seed_42/run_01/model_architecture.png`.
The training script generates it with `tf.keras.utils.plot_model()`.

On Windows, install Graphviz and add it to `PATH` to generate the diagram.
Run `dot -V` to check the installation. Training can proceed if diagram
generation fails.

### DistilBERT

#### Input and preprocessing

The saved WordPiece tokenizer converts raw text into token IDs, adds special
tokens such as `[CLS]` and `[SEP]`, and supplies an attention mask. This project
uses a limit of 256 tokens, including special tokens, for both fine-tuning
and API inference.

#### Encoder and classifier

The DistilBERT encoder has six Transformer layers, with 12 self-attention
heads per layer and a hidden size of 768. It produces a contextual
representation for each input token.

The classification head takes the final representation of the `[CLS]` token
and passes it through a linear layer, ReLU activation, dropout, and a final
linear layer. The resulting two logits correspond to the negative and
positive classes. During inference, the API applies softmax to the logits
and returns the probability of the positive class.

---

## Training Configuration

Both reference runs used seed 42 and the same frozen IMDb splits, with
19,824 training reviews and 4,957 validation reviews. The official test split
was held out until the final comparison.

### BiLSTM

The BiLSTM was trained from scratch with batches of 16 and a sequence length
of 200 tokens. Training used Adam and binary cross-entropy, with a maximum of
10 epochs. Early stopping monitored validation loss with a patience of two
epochs and restored the weights with the lowest validation loss.

### DistilBERT

The reference run (`run_01`) started from the pretrained
`distilbert/distilbert-base-uncased` checkpoint. It fine-tuned both the
encoder and the classification head for one epoch with AdamW, a learning
rate of `2e-5`, batches of two, and a limit of 256 tokens.

The head-only variants froze the encoder and trained the classification head
for one or three epochs. Their validation results are reported below.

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

### Checkpoint served by the API

The API serves the fully fine-tuned DistilBERT checkpoint (`run_01`). It
achieved the highest positive-class F1 on the frozen validation split
among the four runs: 89.65%, compared with 84.83% and 83.39% for the
two DistilBERT head-only runs and 81.70% for the BiLSTM baseline.

For the CPU demo, we prioritized classification quality. In the warm CPU
benchmark, DistilBERT processed one review at a time with a median latency
of 284 ms and a 95th-percentile latency of 623 ms. We considered that latency
acceptable for the demo. These timings cover preprocessing and inference.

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

For DistilBERT training or API serving, install the additional dependencies
described in [Run the API](#run-the-api).

---

## Train the Model

### Train the BiLSTM

Prepare the [local IMDb exports](#prepare-the-local-exports), activate the virtual environment, and run the commands from the project root. Commit the training code before a baseline run so the Git commit recorded in `config.json` identifies the code used.

Run the baseline with the default run name:

```bash
python -m src.bilstm_model.training
```

The default command writes to `model/bilstm/seed_42/run_01/`. For a new experiment, choose a fresh run name that describes the change. For example, after configuring a variant with a sequence length of 300 tokens:

```bash
python -c "from src.bilstm_model.training import main; main('run_01_seq300')"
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

Prepare the local IMDb exports as described in the Dataset section. Activate
the virtual environment and install the dependencies under [Run the API](#run-the-api).

To reproduce the full fine-tuning settings of `run_01`, train for one epoch on
the frozen IMDb training split and validate on the full validation split:

```bash
python -m src.distilbert_model.training --run-name run_01_repro --epochs 1 --batch-size 2 --train-limit 19824 --val-limit 4957
```

To train only the classification head while keeping the DistilBERT encoder frozen,
add `--head-only`. For example, the three-epoch head-only experiment can be
reproduced with:

```bash
python -m src.distilbert_model.training --run-name run_03_head_only_3epochs_repro --epochs 3 --batch-size 2 --train-limit 19824 --val-limit 4957 --head-only
```

Choose an unused name for `--run-name`. The script saves the run configuration,
loss history, model, and tokenizer under `model/distilbert/seed_42/<run-name>/`.

Evaluate the saved checkpoint on the frozen validation split. Use the same run
name as in the training command:

```bash
python -m src.distilbert_model.evaluation model/distilbert/seed_42/run_01_repro/checkpoint
```

The evaluation prints accuracy, positive-class precision, recall, F1, and the
confusion matrix. It also writes `validation_metrics.json` in the run directory.
The official IMDb test split was evaluated separately in the final comparison.

---

## Run the API

From the project root, activate the virtual environment. To use the CPU-only
PyTorch build from the benchmark, install it first.

```bash
python -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
```

Install the project dependencies for DistilBERT and FastAPI.

```bash
python -m pip install -r requirements-distilbert.txt
```

The API serves the fine-tuned DistilBERT checkpoint at
`model/distilbert/seed_42/run_01/checkpoint/`. This directory must contain
the saved model weights, model configuration, and tokenizer files.

Create `model/distilbert/seed_42/run_01/serving.json` next to the `checkpoint/`
directory with the following contents.

```json
{
  "model_id": "distilbert",
  "model_version": "seed_42/run_01"
}
```

Start the server from the project root.

```bash
python -m uvicorn app.main:app --reload
```

Wait for `Application startup complete.` before sending a request. The
`--reload` option restarts the server when source files change during
development. Press `Ctrl+C` to stop the server.

---

## Run the Streamlit Client

Follow [Run the API](#run-the-api) to set up the API dependencies and
the local DistilBERT checkpoint. When working on the Streamlit client,
start the API from the project root with:

```bash
python -m uvicorn app.main:app
```

Wait for `Application startup complete.`, then open a second terminal
in the project root and activate the virtual environment. Install the
client dependencies and start Streamlit:

```bash
python -m pip install -r requirements-streamlit.txt
python -m streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501), enter one movie review,
and click **Analyze**. The client sends one `POST /predict` request per
valid submission and displays the predicted label, positive probability,
model ID, and model version. The positive probability always refers to
the `positive` class. For example, `0.0085` is displayed as `0.85%`
even when the predicted label is `negative`.

---

## API Documentation

FastAPI provides interactive documentation at
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

---

## Example Request

Send a `POST` request to `/predict` with `Content-Type: application/json`.
Each request contains one text and produces one prediction. A missing,
empty, or whitespace-only `text` returns HTTP `422`.

```json
{
  "text": "I hated this movie. The plot was boring."
}
```

---

## Example Response

The request above returned HTTP `200` with the local reference checkpoint.

```json
{
  "prediction": "negative",
  "positive_probability": 0.008508012630045414,
  "model_id": "distilbert",
  "model_version": "seed_42/run_01"
}
```

- `prediction` is the selected label, `positive` or `negative`.
- `positive_probability` is the probability assigned to the positive class
  for either label. The API selects `positive` when this value is at least
  `0.5`, and `negative` otherwise.
- `model_id` identifies the model used for inference.
- `model_version` identifies the fine-tuned run used for inference.

---

## Notes on Model Loading

FastAPI loads the saved model, tokenizer, and serving metadata at application
startup. The model and tokenizer are loaded from local files. The tokenizer
truncates inputs to at most 256 tokens, including special tokens.

---

## Tests

From the project root, activate the virtual environment and install the
DistilBERT and development dependencies.

```bash
python -m pip install -r requirements-distilbert.txt -r requirements-dev.txt
```

Run the automated tests.

```bash
python -m unittest discover -s tests -v
```

The suite covers input validation, internal error handling, the HTTP response
contract, and the calculation of the positive-class probability from simulated
logits. The API tests use mocks and run without the local checkpoint or a
running Uvicorn server.

The local checkpoint was also checked separately with FastAPI's `TestClient`.
One positive and one negative example each returned HTTP `200` and the four
fields shown above.

---

## Future Improvements

- Improve performance through hyperparameter tuning
- Compare BiLSTM with GRU, CNN, and Transformer-based models
- Containerize the application with Docker
- Deploy the API to Google Cloud Run
