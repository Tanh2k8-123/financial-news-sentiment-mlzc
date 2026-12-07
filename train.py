"""Reproducible training and ONNX export script for Financial News Sentiment Classification.

Supports three reproducible training modes using the exact same Stratified 60/20/20 split
(random_state=42) on deduplicated Financial PhraseBank (Sentences_50Agree):

1. Classical NLP pipeline (default, fast CPU — ~2s):
       uv run python train.py --mode classical

   Trains a tuned Word + Character-WB TF-IDF + Calibrated LinearSVC pipeline,
   evaluates on validation and held-out test sets, and saves `models/tfidf_pipeline.bin`.

2. Single Deep Learning Transformer + ONNX INT8 export:
       uv run python train.py --mode transformer --backbone distilbert-base-uncased --epochs 3 --lr 3e-5 --dropout 0.2

3. Multi-Architecture Transformer Tuning Sweep + ONNX INT8 export:
       uv run python train.py --mode sweep

   Compares multiple clean pretrained backbones (`google/electra-small-discriminator`,
   `distilbert-base-uncased`) across learning rate and dropout settings on the validation
   split, selects the highest validation Macro-F1 model, evaluates ONCE on the held-out
   test set, and exports quantized ONNX INT8 (`models/onnx/model_int8.onnx`) + Rust
   fast tokenizer (`models/onnx/tokenizer.json`).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "financial_phrasebank_50agree.csv"
MODELS_DIR = BASE_DIR / "models"
ONNX_DIR = MODELS_DIR / "onnx"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_NAMES = ["negative", "neutral", "positive"]


def load_and_split_data(
    data_path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not data_path.exists():
        print(f"[data] {data_path} not found. Running data/download_data.py ...")
        from data.download_data import main as download_main

        download_main()

    df = pd.read_csv(data_path)
    df = (
        df.dropna(subset=["sentence", "label"])
        .drop_duplicates(subset=["sentence"])
        .reset_index(drop=True)
    )
    df["label_id"] = df["label"].map(LABEL_TO_ID).astype(int)

    df_full_train, df_test = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )
    df_train, df_val = train_test_split(
        df_full_train,
        test_size=0.25,  # 0.25 * 0.80 = 0.20 of total
        random_state=RANDOM_STATE,
        stratify=df_full_train["label_id"],
    )
    return (
        df_train.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_full_train.reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    report = classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "negative_recall": round(
            float(recall_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)), 4
        ),
        "per_class_f1": {
            lbl: round(float(report[lbl]["f1-score"]), 4) for lbl in LABEL_NAMES
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def build_classical_pipeline(c_value: float = 0.5) -> Pipeline:
    """Word + character-wb TF-IDF combined with probability-calibrated LinearSVC."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )
    base_svc = LinearSVC(
        C=c_value,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    calibrated_svc = CalibratedClassifierCV(base_svc, cv=5, method="sigmoid")
    return Pipeline([("features", features), ("clf", calibrated_svc)])


def train_classical(c_value: float = 0.5) -> dict:
    df_train, df_val, df_full_train, df_test = load_and_split_data()
    print(
        f"[split] train={len(df_train):,}, val={len(df_val):,}, "
        f"full_train={len(df_full_train):,}, test={len(df_test):,}"
    )

    # 1. Validation evaluation + 5-fold CV stability check
    val_pipeline = build_classical_pipeline(c_value=c_value)
    val_pipeline.fit(df_train["sentence"].tolist(), df_train["label_id"].values)
    val_pred = val_pipeline.predict(df_val["sentence"].tolist())
    val_metrics = evaluate_predictions(df_val["label_id"].values, val_pred)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        build_classical_pipeline(c_value=c_value),
        df_full_train["sentence"].tolist(),
        df_full_train["label_id"].values,
        cv=cv,
        scoring="f1_macro",
    )

    # 2. Final fit on full_train (80%) and single evaluation on held-out test (20%)
    t0 = time.perf_counter()
    final_pipeline = build_classical_pipeline(c_value=c_value)
    final_pipeline.fit(df_full_train["sentence"].tolist(), df_full_train["label_id"].values)
    train_seconds = round(time.perf_counter() - t0, 2)

    test_pred = final_pipeline.predict(df_test["sentence"].tolist())
    test_metrics = evaluate_predictions(df_test["label_id"].values, test_pred)

    # Benchmark CPU latency per headline
    sample_texts = df_test["sentence"].iloc[:100].tolist()
    t_inf = time.perf_counter()
    for text in sample_texts:
        final_pipeline.predict_proba([text])
    avg_latency_ms = round(((time.perf_counter() - t_inf) / len(sample_texts)) * 1000.0, 3)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "tfidf_pipeline.bin"
    with out_path.open("wb") as f:
        pickle.dump(final_pipeline, f)

    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)

    result = {
        "model_name": "Word+Char TF-IDF + Calibrated LinearSVC",
        "hyperparameters": {"C": c_value, "class_weight": "balanced", "calibration": "sigmoid_cv5"},
        "dataset": "FinancialPhraseBank-v1.0 (Sentences_50Agree, deduplicated)",
        "split": {"train": len(df_train), "val": len(df_val), "test": len(df_test), "seed": RANDOM_STATE},
        "cv5_macro_f1_mean": round(float(cv_scores.mean()), 4),
        "cv5_macro_f1_std": round(float(cv_scores.std()), 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "train_seconds": train_seconds,
        "cpu_latency_ms_per_sample": avg_latency_ms,
        "artifact_path": "models/tfidf_pipeline.bin",
        "artifact_size_mb": size_mb,
    }

    metadata = _load_existing_metadata()
    metadata["classical"] = result
    metadata["recommended_backend"] = (
        "onnx_transformer_int8" if (ONNX_DIR / "model_int8.onnx").exists() else "tfidf_classical"
    )
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Classical Model Results ===")
    print(f"  5-Fold CV Macro F1 : {result['cv5_macro_f1_mean']:.4f} +/- {result['cv5_macro_f1_std']:.4f}")
    print(f"  Validation Macro F1: {val_metrics['macro_f1']:.4f} (Neg Recall: {val_metrics['negative_recall']:.4f})")
    print(f"  Test Macro F1      : {test_metrics['macro_f1']:.4f} (Neg Recall: {test_metrics['negative_recall']:.4f})")
    print(f"  Test Accuracy      : {test_metrics['accuracy']:.4f}")
    print(f"  Artifact saved     : {out_path} ({size_mb} MB, {avg_latency_ms} ms/headline)")
    return result


def _import_dl_libs():
    try:
        import onnxruntime as ort
        import torch
        import torch.nn as nn
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from torch.utils.data import DataLoader, Dataset
        from transformers import (
            AutoConfig,
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )

        return (
            ort,
            torch,
            nn,
            QuantType,
            quantize_dynamic,
            DataLoader,
            Dataset,
            AutoConfig,
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )
    except ImportError as exc:
        raise SystemExit(
            "Deep learning dependencies are missing. Install with `uv sync --extra dl` "
            "or run on Google Colab using `notebooks/colab_finetune_onnx.ipynb`."
        ) from exc


def _fit_transformer_trial(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    backbone: str,
    lr: float,
    dropout: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    max_length: int,
) -> dict:
    """Train one Transformer configuration on df_train and checkpoint best epoch on df_val."""
    (
        _ort,
        torch,
        nn,
        _QuantType,
        _quantize_dynamic,
        DataLoader,
        Dataset,
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    ) = _import_dl_libs()

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"\n[trial] device={device} | backbone={backbone} | "
        f"lr={lr} | dropout={dropout} | epochs={epochs} | batch_size={batch_size}"
    )

    tokenizer = AutoTokenizer.from_pretrained(backbone)

    class NewsDataset(Dataset):
        def __init__(self, texts: list[str], labels: np.ndarray):
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding=False,
                max_length=max_length,
            )
            self.labels = labels.astype(np.int64)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict:
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = int(self.labels[idx])
            return item

    def collate_dynamic(features: list[dict]) -> dict:
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        to_pad = [{k: v for k, v in f.items() if k != "labels"} for f in features]
        batch = tokenizer.pad(to_pad, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

    train_loader = DataLoader(
        NewsDataset(df_train["sentence"].tolist(), df_train["label_id"].values),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_dynamic,
    )
    val_loader = DataLoader(
        NewsDataset(df_val["sentence"].tolist(), df_val["label_id"].values),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate_dynamic,
    )

    config = AutoConfig.from_pretrained(backbone, num_labels=3)
    if hasattr(config, "seq_classif_dropout"):
        config.seq_classif_dropout = dropout
    if hasattr(config, "classifier_dropout") and config.classifier_dropout is not None:
        config.classifier_dropout = dropout
    if hasattr(config, "hidden_dropout_prob"):
        config.hidden_dropout_prob = dropout

    model = AutoModelForSequenceClassification.from_pretrained(backbone, config=config)
    model.to(device)

    # Inverse-frequency class weights computed ONLY on training split
    counts = np.bincount(df_train["label_id"].values, minlength=3).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    def predict_loader(loader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                labels = batch.pop("labels").numpy()
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                preds.append(logits.argmax(dim=-1).cpu().numpy())
                trues.append(labels)
        return np.concatenate(trues), np.concatenate(preds)

    best_val_f1 = -1.0
    best_val_metrics = None
    best_state = None
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        y_val_true, y_val_pred = predict_loader(val_loader)
        val_metrics = evaluate_predictions(y_val_true, y_val_pred)
        avg_loss = round(running_loss / len(train_loader), 4)
        history.append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})
        print(
            f"  Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | neg_recall={val_metrics['negative_recall']:.4f}",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_metrics = val_metrics
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.perf_counter() - t0, 2)
    return {
        "backbone": backbone,
        "hyperparameters": {
            "backbone": backbone,
            "lr": lr,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "batch_size": batch_size,
            "max_length": max_length,
            "class_weighted_loss": True,
        },
        "val_metrics": best_val_metrics,
        "train_seconds": train_seconds,
        "history": history,
        "best_state": best_state,
        "config": config,
        "tokenizer": tokenizer,
    }


def _export_and_evaluate_winner(
    trial: dict,
    df_test: pd.DataFrame,
    sweep_summary: list[dict] | None = None,
) -> dict:
    """Evaluate winning Transformer once on held-out df_test and export ONNX FP32 -> INT8."""
    (
        ort,
        torch,
        _nn,
        QuantType,
        quantize_dynamic,
        DataLoader,
        Dataset,
        _AutoConfig,
        AutoModelForSequenceClassification,
        _AutoTokenizer,
        _get_linear_schedule_with_warmup,
    ) = _import_dl_libs()

    backbone = trial["backbone"]
    max_length = trial["hyperparameters"]["max_length"]
    tokenizer = trial["tokenizer"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForSequenceClassification.from_pretrained(backbone, config=trial["config"])
    model.load_state_dict(trial["best_state"])
    model.to(device).eval()

    class TestDataset(Dataset):
        def __init__(self, texts: list[str], labels: np.ndarray):
            self.encodings = tokenizer(texts, truncation=True, padding=False, max_length=max_length)
            self.labels = labels.astype(np.int64)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict:
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = int(self.labels[idx])
            return item

    def collate_dynamic(features: list[dict]) -> dict:
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        to_pad = [{k: v for k, v in f.items() if k != "labels"} for f in features]
        batch = tokenizer.pad(to_pad, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

    test_loader = DataLoader(
        TestDataset(df_test["sentence"].tolist(), df_test["label_id"].values),
        batch_size=64,
        shuffle=False,
        collate_fn=collate_dynamic,
    )
    pt_preds, pt_trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            pt_preds.append(model(**batch).logits.argmax(dim=-1).cpu().numpy())
            pt_trues.append(labels)
    pytorch_test_metrics = evaluate_predictions(np.concatenate(pt_trues), np.concatenate(pt_preds))

    # Export to ONNX FP32 on CPU, then quantize dynamically to INT8
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = ONNX_DIR / "model_fp32.onnx"
    int8_path = ONNX_DIR / "model_int8.onnx"

    model_cpu = model.to("cpu").eval()
    dummy = tokenizer(
        "Operating profit rose to EUR 13.1 mn.",
        return_tensors="pt",
        max_length=max_length,
        padding="max_length",
        truncation=True,
    )
    uses_token_type_ids = "token_type_ids" in dummy and "distilbert" not in backbone.lower()

    if uses_token_type_ids:
        dummy_inputs = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
        input_names = ["input_ids", "attention_mask", "token_type_ids"]
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        }
    else:
        dummy_inputs = (dummy["input_ids"], dummy["attention_mask"])
        input_names = ["input_ids", "attention_mask"]
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        }

    export_kwargs = dict(
        f=str(fp32_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model_cpu, dummy_inputs, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy_inputs, **export_kwargs)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    tokenizer.save_pretrained(str(ONNX_DIR))

    # Validate quantized ONNX model on held-out test set + CPU latency benchmark
    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    expected_names = {inp.name for inp in session.get_inputs()}

    onnx_preds = []
    for start in range(0, len(df_test), 64):
        batch_texts = df_test["sentence"].iloc[start : start + 64].tolist()
        enc = tokenizer(
            batch_texts, truncation=True, padding=True, max_length=max_length, return_tensors="np"
        )
        ort_inputs = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in expected_names:
            ort_inputs["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
        logits = session.run(None, ort_inputs)[0]
        onnx_preds.append(logits.argmax(axis=-1))
    onnx_test_metrics = evaluate_predictions(df_test["label_id"].values, np.concatenate(onnx_preds))

    sample_texts = df_test["sentence"].iloc[:50].tolist()
    t_inf = time.perf_counter()
    for text in sample_texts:
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="np")
        ort_inputs = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in expected_names:
            ort_inputs["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
        session.run(None, ort_inputs)
    avg_latency_ms = round(((time.perf_counter() - t_inf) / len(sample_texts)) * 1000.0, 2)

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)

    result = {
        "model_name": f"{backbone} (PyTorch fine-tuned -> ONNX INT8)",
        "hyperparameters": trial["hyperparameters"],
        "val_metrics": trial["val_metrics"],
        "pytorch_test_metrics": pytorch_test_metrics,
        "onnx_int8_test_metrics": onnx_test_metrics,
        "train_seconds": trial["train_seconds"],
        "cpu_latency_ms_per_sample": avg_latency_ms,
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "artifact_path": "models/onnx/model_int8.onnx",
        "history": trial["history"],
    }
    if sweep_summary is not None:
        result["sweep_results"] = sweep_summary

    metadata = _load_existing_metadata()
    metadata["transformer_onnx"] = result
    metadata["recommended_backend"] = "onnx_transformer_int8"
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Winning Transformer + ONNX INT8 Results ===")
    print(f"  Backbone           : {backbone}")
    print(f"  Val Macro F1       : {trial['val_metrics']['macro_f1']:.4f}")
    print(f"  PyTorch Test F1    : {pytorch_test_metrics['macro_f1']:.4f} (Neg Recall: {pytorch_test_metrics['negative_recall']:.4f})")
    print(f"  ONNX INT8 Test F1  : {onnx_test_metrics['macro_f1']:.4f} (Neg Recall: {onnx_test_metrics['negative_recall']:.4f})")
    print(f"  ONNX INT8 Accuracy : {onnx_test_metrics['accuracy']:.4f}")
    print(f"  Model size         : FP32={fp32_mb} MB -> INT8={int8_mb} MB")
    print(f"  CPU latency        : {avg_latency_ms} ms/headline")
    return result


def train_transformer(
    backbone: str = "distilbert-base-uncased",
    lr: float = 3e-5,
    dropout: float = 0.2,
    weight_decay: float = 0.01,
    epochs: int = 4,
    batch_size: int = 32,
    max_length: int = 128,
) -> dict:
    df_train, df_val, _df_full_train, df_test = load_and_split_data()
    trial = _fit_transformer_trial(
        df_train=df_train,
        df_val=df_val,
        backbone=backbone,
        lr=lr,
        dropout=dropout,
        weight_decay=weight_decay,
        epochs=epochs,
        batch_size=batch_size,
        max_length=max_length,
    )
    return _export_and_evaluate_winner(trial, df_test)


def run_transformer_sweep(batch_size: int = 32, max_length: int = 128) -> dict:
    """Compare multiple Transformer architectures, learning rates, and dropout rates."""
    df_train, df_val, _df_full_train, df_test = load_and_split_data()
    configs = [
        {"backbone": "google/electra-small-discriminator", "lr": 5e-5, "dropout": 0.1, "epochs": 4},
        {"backbone": "google/electra-small-discriminator", "lr": 8e-5, "dropout": 0.2, "epochs": 4},
        {"backbone": "distilbert-base-uncased", "lr": 3e-5, "dropout": 0.1, "epochs": 3},
        {"backbone": "distilbert-base-uncased", "lr": 3e-5, "dropout": 0.2, "epochs": 4},
    ]

    trials = []
    sweep_summary = []
    for cfg in configs:
        trial = _fit_transformer_trial(
            df_train=df_train,
            df_val=df_val,
            backbone=cfg["backbone"],
            lr=cfg["lr"],
            dropout=cfg["dropout"],
            weight_decay=0.01,
            epochs=cfg["epochs"],
            batch_size=batch_size,
            max_length=max_length,
        )
        trials.append(trial)
        sweep_summary.append(
            {
                "backbone": cfg["backbone"],
                "lr": cfg["lr"],
                "dropout": cfg["dropout"],
                "epochs": cfg["epochs"],
                "val_macro_f1": trial["val_metrics"]["macro_f1"],
                "val_accuracy": trial["val_metrics"]["accuracy"],
                "val_negative_recall": trial["val_metrics"]["negative_recall"],
                "train_seconds": trial["train_seconds"],
            }
        )

    sweep_summary.sort(key=lambda r: r["val_macro_f1"], reverse=True)
    winner = max(trials, key=lambda t: t["val_metrics"]["macro_f1"])

    print("\n=== Transformer Sweep Summary (Validation Set) ===")
    for row in sweep_summary:
        print(
            f"  {row['backbone']:35s} | lr={row['lr']:.0e} | drop={row['dropout']} | "
            f"val_f1={row['val_macro_f1']:.4f} | neg_rec={row['val_negative_recall']:.4f} | {row['train_seconds']}s"
        )

    return _export_and_evaluate_winner(winner, df_test, sweep_summary=sweep_summary)


def _load_existing_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Financial News Sentiment models.")
    parser.add_argument(
        "--mode",
        choices=["classical", "transformer", "sweep"],
        default="classical",
        help="Training mode: `classical` (fast CPU TF-IDF), `transformer`, or `sweep`.",
    )
    parser.add_argument("--c-value", type=float, default=0.5, help="LinearSVC regularization C.")
    parser.add_argument("--backbone", default="distilbert-base-uncased", help="HF backbone name.")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate for Transformer.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate for Transformer.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs for Transformer.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--max-length", type=int, default=128, help="Max token sequence length.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "classical":
        train_classical(c_value=args.c_value)
    elif args.mode == "sweep":
        run_transformer_sweep(batch_size=args.batch_size, max_length=args.max_length)
    else:
        train_transformer(
            backbone=args.backbone,
            lr=args.lr,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )


if __name__ == "__main__":
    main()
