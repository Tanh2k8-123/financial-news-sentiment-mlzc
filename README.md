# Financial News Sentiment Classifier & Risk Alert API

> **Machine Learning Zoomcamp 2026 — Capstone Project 1**
> End-to-end NLP sentiment classification system for financial news headlines, comparing 5 tuned classical ML model families (`scikit-learn`, `LightGBM`, `XGBoost`) against a fine-tuned PyTorch **DistilBERT** model exported and quantized to **ONNX INT8**, served via `FastAPI` + `onnxruntime` (zero PyTorch in production), packaged with `uv` and `Docker`, and ready for free cloud deployment on **Hugging Face Spaces**.

---

## 1. Problem Description

Financial analysts, portfolio managers, and risk officers process thousands of corporate press releases and news wires daily. Missing an early downside headline (profit warnings, factory shutdowns, margin contraction, operational disruptions) carries direct financial cost, while most daily announcements are routine neutral updates.

This project solves a **3-class supervised NLP classification problem**:
* **Input:** An English financial news sentence or headline.
* **Output:**
  * Investor sentiment label: `negative`, `neutral`, or `positive`
  * Calibrated class probabilities (`probabilities`) and confidence score
  * Actionable **`risk_alert`** flag (`true` when predicted `negative` or `P(negative) >= 0.40`) for early downside risk routing.

### Why Macro F1 & Negative Recall?
In the cleaned dataset, classes are strongly imbalanced (**59.4% `neutral`**, **28.2% `positive`**, **12.5% `negative`**). Raw accuracy rewards predicting the majority `neutral` class. Therefore we optimize:
1. **Primary metric:** **Macro F1-score** (equal weight across all three sentiment classes)
2. **Risk metric:** **Recall on `negative`** (minimizing missed downside surprises) + Confusion Matrix inspection.

### System Architecture

```text
FinancialPhraseBank-v1.0 (Hugging Face ZIP)
        │
        ▼
data/download_data.py  ──► Deduplicated UTF-8 CSV (4,838 unique sentences)
        │
        ▼
Stratified 60/20/20 Split (random_state=42, zero overlap verified)
        ├──► notebook.ipynb / train.py --mode classical
        │       └──► Word+Char TF-IDF + Calibrated LinearSVC (4.81 MB)
        └──► notebooks/colab_finetune_onnx.ipynb / train.py --mode transformer
                └──► DistilBERT (PyTorch FP32, 255.6 MB) ──► ONNX INT8 (64.3 MB)
                                │
                                ▼
                   predict.py (FastAPI + Pydantic)
                 [onnxruntime + Rust tokenizers | sklearn fallback]
                                │
                                ▼
                Dockerfile (uv, Python 3.12, zero PyTorch)
                                │
                                ▼
                  Hugging Face Spaces (Docker Cloud)
```

---

## 2. Dataset & EDA Summary

* **Source:** **Financial PhraseBank v1.0** (Malo et al., 2014 — `takala/financial_phrasebank` on Hugging Face Hub), annotated by finance domain experts from an investor perspective.
* **Reproducibility:** Both `data/download_data.py` (downloads the official archive directly without API keys) and the cleaned primary CSV (`data/financial_phrasebank_50agree.csv`, ~580 KB) are committed to the repository.

### Key EDA Findings (from [`notebook.ipynb`](notebook.ipynb))
* **Data audit & leakage prevention:** Across the 4 annotator-agreement tiers, `Sentences_50Agree` contains **4,846 raw rows**, including **8 exact duplicate sentences** and **2 conflicting-label rows**. Removing duplicates *before* splitting yields **4,838 unique rows**, **0 missing values**, and **0 train/val/test sentence overlap**.
* **Class imbalance:** `neutral` = 2,872 (59.36%), `positive` = 1,362 (28.15%), `negative` = 604 (12.48%) — a **4.75 : 1** imbalance ratio.
* **Compact text length:** Median headline length is **21–24 words** (max 81 words), so `max_length=128` tokens covers ~100% of inputs without truncation.
* **Strong numeric financial signal:** Percentages, currencies (`EUR`/`USD`), and magnitudes (`mn`, `million`, `billion`) appear in **54.1%** of `negative` and **42.5%** of `positive` headlines, versus only **22.6%** of `neutral` statements.
* **Lexical contrast & word clouds:** Bigrams cleanly separate directional earnings moves (*operating loss*, *profit fell* vs. *operating profit*, *net sales*, *profit rose*).

> **Anti-Leakage Note on Pretrained Financial Models:** We intentionally **do not** use `ProsusAI/finbert` because it was pre-trained/fine-tuned on Financial PhraseBank itself, which would leak test labels. Our Deep Learning pipeline fine-tunes clean backbones (`distilbert-base-uncased` and `google/electra-small-discriminator`).

---

## 3. Modeling, Hyperparameter Tuning & Head-to-Head Results

All models are evaluated on the **exact same Stratified 60/20/20 split** (`train=2,902`, `val=968`, `test=968`, `random_state=42`).

### Stage A — Classical NLP Benchmark (Validation Set, 5 Model Families)

| Model Family | Best Tuned Configuration | Val Macro F1 | Val Weighted F1 | Val Accuracy | Neg Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LinearSVC** *(Classical Champion)* | Word(1–2) + Char-WB(3–5) TF-IDF, `C=0.5`, `class_weight="balanced"` | **0.7346** | **0.7692** | **0.7727** | **0.6612** |
| **LogisticRegression** | Word(1–2) + Char-WB(3–5) TF-IDF, `C=2.0`, `class_weight="balanced"` | 0.7227 | 0.7604 | 0.7624 | 0.6529 |
| **XGBoost** | TF-IDF (6k features), `max_depth=4`, `lr=0.08`, weighted samples | 0.6973 | 0.7516 | 0.7655 | 0.5207 |
| **ComplementNB** | Word(1–2) + Char-WB(3–5) TF-IDF, `alpha=0.1` | 0.6895 | 0.7417 | 0.7469 | 0.5950 |
| **LightGBM** | TF-IDF (6k features), `num_leaves=15`, `lr=0.1`, `class_weight="balanced"` | 0.6671 | 0.7160 | 0.7200 | 0.5702 |

* **5-Fold Stratified CV (`full_train`, 3,870 rows):** `Word+Char TF-IDF + Calibrated LinearSVC (C=0.5, balanced)` achieved **0.7375 ± 0.0122** Macro F1 (lowest variance across folds).

### Stage B — Deep Learning Upgrade: PyTorch DistilBERT → ONNX INT8

Using [`notebooks/colab_finetune_onnx.ipynb`](notebooks/colab_finetune_onnx.ipynb) on Google Colab T4 GPU, we swept `distilbert-base-uncased` and `google/electra-small-discriminator` across learning rates (`2e-5`, `3e-5`, `5e-5`) and dropout rates (`0.1`, `0.2`, `0.3`) with inverse-frequency class-weighted `CrossEntropyLoss`.

* **Winning Transformer:** `distilbert-base-uncased` (`lr=5e-5`, `dropout=0.3`, `epochs=4`, `max_length=128`) — **Validation Macro F1 = 0.8335** (**+0.0989** over classical champion).
* **ONNX Dynamic INT8 Quantization:** Compressed the PyTorch model **4×** from **255.55 MB (FP32)** down to **64.27 MB (INT8)** while preserving >99% of test F1 and running pure-CPU inference without PyTorch!

### Head-to-Head Held-Out Test Comparison (968 Unseen Headlines)

| Model / Serving Backend | Test Macro F1 | Test Accuracy | Neg Recall | Neg F1 | Artifact Size | API Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Word+Char TF-IDF + Calibrated LinearSVC** (`tfidf_classical`) | 0.7328 | 0.7800 | 0.6198 *(75/121)* | 0.6881 | 4.81 MB | ~13 ms |
| **DistilBERT Fine-tuned (PyTorch FP32)** *(Colab eval)* | **0.8254** | **0.8399** | 0.8760 *(106/121)* | — | 255.55 MB | GPU / heavy |
| **DistilBERT ONNX INT8** *(Colab CPU eval)* | **0.8180** | **0.8316** | **0.9008** *(109/121)* | — | **64.27 MB** | 25.2 ms |
| **DistilBERT ONNX INT8 (`predict.py` FastAPI production)** | **0.8122** | **0.8285** | **0.8843** *(107/121)* | **0.8359** | **64.27 MB** | **25–44 ms** |

**Impact on Real Downside Risk Detection:**
* Upgrading from TF-IDF to **DistilBERT ONNX INT8** boosted **Macro F1 by +8.0 points** and **Negative Recall by +26.5 points** (cutting missed negative headlines from **46 down to 14** out of 121 — a net gain of **+32 caught downside alerts**!).
* Real unseen test headlines that fooled TF-IDF but were caught by DistilBERT ONNX INT8:
  * *"Seven-month sales of Ragutis ... declined by 11.2 percent, to 15.41 million liters."* → TF-IDF predicted `positive` (`p_neg=0.26`), ONNX predicted **`negative` (`p_neg=0.99`)**.
  * *"At this growth rate, paying off the national debt will be extremely painful."* → TF-IDF predicted `neutral` (`p_neg=0.02`), ONNX predicted **`negative` (`p_neg=0.98`)**.
  * *"Nokia s U.S. shares were 3.3 percent lower at $ 12.73 by 1750 GMT."* → TF-IDF predicted `neutral` (`p_neg=0.37`), ONNX predicted **`negative` (`p_neg=0.96`)**.

---

## 4. Project Structure

```text
financial-news-sentiment-mlzc/
├── README.md
├── pyproject.toml                   # uv dependency spec (lean prod deps + dev + optional dl)
├── uv.lock                          # Locked reproducible environment
├── .python-version                  # Python 3.12
├── Dockerfile                       # Production container (Python 3.12 + uv, zero PyTorch)
├── .dockerignore
├── data/
│   ├── download_data.py             # Fetches official archive & builds clean CSVs
│   ├── dataset_summary.json         # Checksums, duplicate counts & class breakdown
│   ├── financial_phrasebank_50agree.csv
│   └── financial_phrasebank_allagree.csv
├── notebook.ipynb                   # Full EDA, WordClouds, 5-family tuning, CV & error analysis
├── notebooks/
│   └── colab_finetune_onnx.ipynb    # 1-click Colab T4 GPU Transformer sweep + ONNX INT8 export
├── train.py                         # Reproducible training (--mode classical | transformer | sweep)
├── predict.py                       # FastAPI web service (auto-serves ONNX INT8 or TF-IDF)
├── test.py                          # Live HTTP smoke test for local, Docker, or Cloud URLs
├── tests/
│   └── test_api.py                  # Automated FastAPI tests (pytest)
├── models/
│   ├── onnx/
│   │   ├── model_int8.onnx          # Quantized DistilBERT ONNX INT8 (64.27 MB — active default)
│   │   ├── tokenizer.json           # Fast Rust tokenizer config
│   │   └── tokenizer_config.json
│   ├── tfidf_pipeline.bin           # Classical TF-IDF + Calibrated LinearSVC (4.81 MB)
│   ├── transformer_metadata.json    # Colab training & quantization metrics
│   └── model_metadata.json          # Unified validation/test metrics & active backend info
└── docs/
    └── deploy_hf_spaces.md          # Step-by-step Hugging Face Spaces & Render deployment guide
```

---

## 5. Local Setup & Reproducibility (`uv`)

### Prerequisites
* Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)

### Install Dependencies & Activate Environment
```bash
git clone https://github.com/Tanh2k8-123/financial-news-sentiment-mlzc.git
cd financial-news-sentiment-mlzc

# Create .venv and install locked dependencies
uv sync
```

### Re-download Data & Train Models
```bash
# Optional: re-download official Financial PhraseBank archive from Hugging Face
uv run python data/download_data.py

# Train classical champion model (~2 seconds on CPU)
uv run python train.py --mode classical

# (Optional on GPU/Colab) Fine-tune Transformer & export ONNX INT8
uv sync --extra dl
uv run python train.py --mode transformer --backbone distilbert-base-uncased --epochs 4 --lr 5e-5 --dropout 0.3
```

### Run API Locally & Test
```bash
# Start FastAPI server (auto-loads models/onnx/model_int8.onnx on port 7860)
uv run uvicorn predict:app --host 0.0.0.0 --port 7860

# Optional: switch backend via environment variable (auto | onnx | tfidf)
MODEL_BACKEND=tfidf uv run uvicorn predict:app --host 0.0.0.0 --port 7860

# Run automated pytest suite
uv run pytest -v

# Run live endpoint smoke test
uv run python test.py --url http://localhost:7860
```

Interactive Swagger UI is available at `http://localhost:7860/docs`.

---

## 6. Running with Docker

The `Dockerfile` installs only lean production dependencies (`uv sync --frozen --no-dev --no-cache` — **zero PyTorch, zero Jupyter**) and runs as a non-root user (`uid=1000`).

```bash
# Build image
docker build -t financial-sentiment-api .

# Run container (serves ONNX INT8 DistilBERT on CPU)
docker run --rm -p 7860:7860 financial-sentiment-api

# Test containerized API
uv run python test.py --url http://localhost:7860
```

### Example `curl` Request & Response

```bash
curl -X POST http://localhost:7860/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The company issued a profit warning and expects net sales to decline sharply amid weaker demand."}'
```

```json
{
  "sentiment": "negative",
  "confidence": 0.992,
  "probabilities": {
    "negative": 0.992,
    "neutral": 0.005,
    "positive": 0.003
  },
  "risk_alert": true,
  "model_backend": "onnx_transformer_int8",
  "latency_ms": 26.5
}
```

Batch inference is supported via `POST /predict/batch` (`{"texts": ["...", "..."]}`), and telemetry is exposed at `GET /model-info` and `GET /health`.

---

## 7. Cloud Deployment (Hugging Face Spaces / Render)

Full step-by-step deployment instructions (including Git LFS setup for `models/onnx/model_int8.onnx` on Hugging Face Spaces) are documented in [`docs/deploy_hf_spaces.md`](docs/deploy_hf_spaces.md).

* **Live Service URL:** `https://<your-hf-username>-financial-news-sentiment-api.hf.space` *(update after pushing your Space)*
* **Interactive Docs:** `https://<your-hf-username>-financial-news-sentiment-api.hf.space/docs`
* **Verification Command:**
  ```bash
  uv run python test.py --url https://<your-hf-username>-financial-news-sentiment-api.hf.space
  ```

---

## 8. Known Limitations & Next Steps
* **English-only scope:** Financial PhraseBank consists primarily of English European/Nordic financial news; applying to US earnings calls or Vietnamese financial news requires domain adaptation.
* **Single-sentence granularity:** Multi-sentence filings can mix positive revenue with negative margin guidance; extending to Aspect-Based Sentiment Analysis (ABSA) is a natural next step.
* **Production monitoring:** Log predicted confidence distributions and daily `risk_alert` rates to detect domain shift.
