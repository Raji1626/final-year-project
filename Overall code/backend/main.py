import json
import os
import pickle
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from .models import SelfAttentionWithCache
from .preprocessing import clean_text


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.h5")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
TOKENIZER_PATH = os.path.join(MODELS_DIR, "tokenizer.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "model_info.json")


class PredictRequest(BaseModel):
    text: str = Field(..., description="English literary review / paragraph / excerpt")
    review_length_type: Optional[str] = Field(
        None, description="Short / Medium / Long (optional)"
    )
    rating: Optional[int] = Field(
        None, ge=1, le=5, description="Optional numeric rating (1–5)"
    )


class PredictResponse(BaseModel):
    sentiment: str
    confidence: float
    keywords: List[str]
    model_name: str


class ModelInfoResponse(BaseModel):
    model_name: str
    accuracy: float
    f1_score: float


app = FastAPI(
    title="Deep Learning-Based Sentiment Analysis in English Literature",
    description="FastAPI backend for sentiment analysis of English literary reviews.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_label_encoder = None
_tokenizer = None
_model = None
_model_info = None


def _load_artifacts():
    global _label_encoder, _tokenizer, _model, _model_info

    if not os.path.exists(LABEL_ENCODER_PATH) or not os.path.exists(
        TOKENIZER_PATH
    ) or not os.path.exists(METRICS_PATH):
        raise RuntimeError(
            "Model artifacts not found. Please train models first and ensure "
            "label_encoder.pkl, tokenizer.pkl, best_model.h5 and model_info.json "
            "exist under the 'models' directory."
        )

    with open(LABEL_ENCODER_PATH, "rb") as f:
        _label_encoder = pickle.load(f)

    with open(TOKENIZER_PATH, "rb") as f:
        _tokenizer = pickle.load(f)

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        _model_info = json.load(f)

    if os.path.exists(BEST_MODEL_PATH):
        _model = load_model(
            BEST_MODEL_PATH, custom_objects={"SelfAttentionWithCache": SelfAttentionWithCache}
        )
    else:
        # Fallback if a classical ML model was selected and saved as .pkl
        pkl_path = os.path.join(MODELS_DIR, "best_model.pkl")
        if not os.path.exists(pkl_path):
            raise RuntimeError("Best model file not found.")
        with open(pkl_path, "rb") as f:
            _model = pickle.load(f)


@app.on_event("startup")
def on_startup():
    _load_artifacts()


@app.get("/model-info", response_model=ModelInfoResponse)
def get_model_info():
    if not _model_info:
        raise HTTPException(status_code=500, detail="Model info not available.")
    best = _model_info.get("best_model", {})
    return ModelInfoResponse(
        model_name=best.get("name", "Unknown"),
        accuracy=round(float(best.get("accuracy", 0.0)) * 100, 2),
        f1_score=round(float(best.get("f1", 0.0)) * 100, 2),
    )


def _extract_attention_keywords(text: str, top_k: int = 5) -> List[str]:
    """
    If the loaded model contains the SelfAttentionWithCache layer, use its
    cached attention scores to select the top-K words.
    """
    if _model is None or _tokenizer is None:
        return []

    try:
        attn_layer = _model.get_layer("attention")
    except Exception:
        return []

    if not isinstance(attn_layer, SelfAttentionWithCache):
        return []

    cleaned = clean_text(text)
    seq = _tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(
        seq,
        maxlen=_model.input_shape[1],
    )

    # Forward pass to populate attention cache
    _ = _model.predict(padded, verbose=0)

    weights = attn_layer.last_attention_weights
    if weights is None:
        return []

    # weights shape: (batch, timesteps, timesteps); take average over query dimension
    w = weights[0].mean(axis=0)
    seq_ids = padded[0]

    indexed_tokens = [
        (idx, w_i)
        for idx, w_i in zip(seq_ids, w)
        if idx != 0  # skip padding
    ]
    if not indexed_tokens:
        return []

    # Sort by attention score descending
    indexed_tokens.sort(key=lambda x: float(x[1]), reverse=True)
    top_indices = [idx for idx, _ in indexed_tokens[:top_k]]
    words = []
    for idx in top_indices:
        token = _tokenizer.index_word.get(int(idx))
        if token and token not in words:
            words.append(token)
    return words


@app.post("/predict", response_model=PredictResponse)
def predict_sentiment(payload: PredictRequest):
    if _model is None or _label_encoder is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")

    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text input cannot be empty.")

    cleaned = clean_text(payload.text)

    # If the best model is deep learning (default), use tokenizer + Keras
    is_dl = isinstance(_model, type(getattr(_model, "from_config", None)))

    if hasattr(_model, "predict"):
        # Deep learning path
        seq = _tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(
            seq,
            maxlen=_model.input_shape[1],
        )
        probs = _model.predict(padded, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        confidence = float(np.max(probs)) * 100.0
        sentiment = _label_encoder.inverse_transform([pred_idx])[0]
        keywords = _extract_attention_keywords(payload.text)
    else:
        # Classical ML path (model is a dict with 'model' and 'tfidf')
        ml_model = _model["model"]
        tfidf = _model["tfidf"]
        vec = tfidf.transform([cleaned])
        pred_idx = int(ml_model.predict(vec)[0])
        # For classical models we approximate confidence using decision function / probabilities if available
        if hasattr(ml_model, "predict_proba"):
            probs = ml_model.predict_proba(vec)[0]
            confidence = float(np.max(probs)) * 100.0
        else:
            confidence = 100.0
        sentiment = _label_encoder.inverse_transform([pred_idx])[0]
        keywords = []

    best = _model_info.get("best_model", {}) if _model_info else {}
    model_name = best.get("name", "Unknown")

    return PredictResponse(
        sentiment=sentiment,
        confidence=round(confidence, 2),
        keywords=keywords,
        model_name=model_name,
    )

