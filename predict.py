"""FastAPI inference service for Financial News Sentiment Classification.

Automatically serves the quantized Transformer ONNX model (`models/onnx/model_int8.onnx`)
when available, and seamlessly falls back to the classical TF-IDF pipeline
(`models/tfidf_pipeline.bin`). Neither path requires PyTorch at runtime.

Run locally:
    uv run uvicorn predict:app --host 0.0.0.0 --port 7860 --reload
"""

from __future__ import annotations

import json
import os
import pickle
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ONNX_DIR = MODELS_DIR / "onnx"
ONNX_MODEL_PATH = ONNX_DIR / "model_int8.onnx"
ONNX_TOKENIZER_PATH = ONNX_DIR / "tokenizer.json"
TFIDF_MODEL_PATH = MODELS_DIR / "tfidf_pipeline.bin"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
TRANSFORMER_METADATA_PATH = MODELS_DIR / "transformer_metadata.json"

ID_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}
NEGATIVE_ALERT_THRESHOLD = float(os.getenv("NEGATIVE_ALERT_THRESHOLD", "0.40"))
MAX_TOKEN_LENGTH = int(os.getenv("MAX_TOKEN_LENGTH", "128"))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class SentimentPredictor:
    """Unified inference wrapper supporting ONNX Runtime and scikit-learn TF-IDF."""

    def __init__(self) -> None:
        self.backend: str = "unloaded"
        self.session = None
        self.tokenizer = None
        self.pipeline = None
        self.metadata: dict = {}

    def load(self) -> None:
        if METADATA_PATH.exists():
            self.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        if TRANSFORMER_METADATA_PATH.exists():
            self.metadata["transformer_onnx"] = json.loads(
                TRANSFORMER_METADATA_PATH.read_text(encoding="utf-8")
            )

        preferred = os.getenv("MODEL_BACKEND", "auto").strip().lower()

        can_load_onnx = ONNX_MODEL_PATH.exists() and ONNX_TOKENIZER_PATH.exists()
        can_load_tfidf = TFIDF_MODEL_PATH.exists()

        if preferred == "onnx" or (preferred == "auto" and can_load_onnx):
            if not can_load_onnx:
                raise FileNotFoundError(
                    f"ONNX artifacts not found at {ONNX_MODEL_PATH} and {ONNX_TOKENIZER_PATH}"
                )
            self._load_onnx()
            return

        if preferred in {"tfidf", "auto"} and can_load_tfidf:
            self._load_tfidf()
            return

        raise FileNotFoundError(
            "No trained model artifact found. Run `uv run python train.py` first."
        )

    def _load_onnx(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(ONNX_MODEL_PATH),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(ONNX_TOKENIZER_PATH))
        self.tokenizer.enable_truncation(max_length=MAX_TOKEN_LENGTH)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.backend = "onnx_transformer_int8"

    def _load_tfidf(self) -> None:
        with TFIDF_MODEL_PATH.open("rb") as f:
            self.pipeline = pickle.load(f)
        self.backend = "tfidf_classical"

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        if self.backend == "onnx_transformer_int8":
            encodings = self.tokenizer.encode_batch(texts)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array(
                [enc.attention_mask for enc in encodings], dtype=np.int64
            )
            ort_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            # Include token_type_ids if exported model expects it (e.g., BERT/ELECTRA)
            expected_names = {inp.name for inp in self.session.get_inputs()}
            if "token_type_ids" in expected_names:
                ort_inputs["token_type_ids"] = np.array(
                    [enc.type_ids for enc in encodings], dtype=np.int64
                )

            logits = self.session.run(None, ort_inputs)[0]
            probs = softmax(logits)
            return [
                {
                    "negative": round(float(row[0]), 4),
                    "neutral": round(float(row[1]), 4),
                    "positive": round(float(row[2]), 4),
                }
                for row in probs
            ]

        if self.backend == "tfidf_classical":
            probs = self.pipeline.predict_proba(texts)
            classes = list(self.pipeline.classes_)
            results: list[dict[str, float]] = []
            for row in probs:
                prob_map = {}
                for cls_val, p in zip(classes, row):
                    label = ID_TO_LABEL[int(cls_val)] if isinstance(cls_val, (int, np.integer)) else str(cls_val)
                    prob_map[label] = round(float(p), 4)
                results.append(
                    {
                        "negative": prob_map.get("negative", 0.0),
                        "neutral": prob_map.get("neutral", 0.0),
                        "positive": prob_map.get("positive", 0.0),
                    }
                )
            return results

        raise RuntimeError("Model is not loaded.")


predictor = SentimentPredictor()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    predictor.load()
    yield


app = FastAPI(
    title="Financial News Sentiment API",
    description=(
        "Classifies financial news headlines and statements into **negative**, "
        "**neutral**, or **positive** investor sentiment and flags downside risk alerts. "
        "Built for ML Zoomcamp 2026 Capstone 1."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Financial news headline or sentence in English.",
        examples=[
            "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007."
        ],
    )

    @field_validator("text")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 3:
            raise ValueError("Text must contain at least 3 non-whitespace characters.")
        return cleaned


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=64,
        description="List of financial headlines or sentences (1 to 64 items).",
        examples=[
            [
                "Net sales increased by 18% year-on-year beating analyst estimates.",
                "The company issued a profit warning due to weaker European demand.",
                "The annual general meeting will be held on April 15 in Helsinki.",
            ]
        ],
    )

    @field_validator("texts")
    @classmethod
    def validate_items(cls, items: list[str]) -> list[str]:
        cleaned_items: list[str] = []
        for idx, item in enumerate(items):
            cleaned = " ".join(item.strip().split())
            if len(cleaned) < 3 or len(cleaned) > 2000:
                raise ValueError(
                    f"Item at index {idx} must have between 3 and 2000 non-whitespace characters."
                )
            cleaned_items.append(cleaned)
        return cleaned_items


class SentimentScores(BaseModel):
    negative: float
    neutral: float
    positive: float


class PredictResponse(BaseModel):
    sentiment: Literal["negative", "neutral", "positive"]
    confidence: float
    probabilities: SentimentScores
    risk_alert: bool = Field(
        ...,
        description="True when sentiment is negative or P(negative) exceeds the early-warning threshold.",
    )
    model_backend: str
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int
    total_latency_ms: float


def _build_response(prob_map: dict[str, float], latency_ms: float) -> PredictResponse:
    sentiment = max(prob_map, key=prob_map.get)
    confidence = prob_map[sentiment]
    risk_alert = sentiment == "negative" or prob_map["negative"] >= NEGATIVE_ALERT_THRESHOLD
    return PredictResponse(
        sentiment=sentiment,  # type: ignore[arg-type]
        confidence=confidence,
        probabilities=SentimentScores(**prob_map),
        risk_alert=risk_alert,
        model_backend=predictor.backend,
        latency_ms=round(latency_ms, 2),
    )


@app.get("/")
def root() -> dict:
    return {
        "service": "Financial News Sentiment Classifier",
        "model_backend": predictor.backend,
        "docs_url": "/docs",
        "health_url": "/health",
        "endpoints": ["POST /predict", "POST /predict/batch", "GET /model-info"],
    }


@app.get("/health")
def health() -> dict:
    if predictor.backend == "unloaded":
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_backend": predictor.backend,
    }


@app.get("/model-info")
def model_info() -> dict:
    return {
        "active_backend": predictor.backend,
        "negative_alert_threshold": NEGATIVE_ALERT_THRESHOLD,
        "metadata": predictor.metadata,
    }


@app.post("/predict", response_model=PredictResponse)
def predict_single(payload: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    prob_map = predictor.predict_proba([payload.text])[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return _build_response(prob_map, latency_ms)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    t0 = time.perf_counter()
    prob_maps = predictor.predict_proba(payload.texts)
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = total_ms / len(prob_maps)
    predictions = [_build_response(pm, per_item_ms) for pm in prob_maps]
    return BatchPredictResponse(
        predictions=predictions,
        count=len(predictions),
        total_latency_ms=round(total_ms, 2),
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("predict:app", host="0.0.0.0", port=port)
