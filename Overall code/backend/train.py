import json
import os
import pickle
from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

from .models import (
    build_bilstm_model,
    build_cnn_lstm_model,
    build_cnn_model,
    build_lstm_model,
    build_attention_lstm_model,
)
from .preprocessing import (
    clean_text,
    evaluate_predictions,
    load_and_label_dataset,
    make_classical_splits,
)


MAX_WORDS = 20000
MAX_LEN = 200
EMB_DIM = 100


@dataclass
class ModelMetrics:
    name: str
    accuracy: float
    f1: float
    type: str  # "ml" or "dl"


def _train_word2vec(sentences):
    """
    Optional Word2Vec training to reflect the paper's methodology.
    The embeddings are not strictly required for the DL models but can be
    reused or extended later if needed.
    """
    tokenized = [s.split() for s in sentences]
    if not tokenized:
        return None
    model = Word2Vec(
        sentences=tokenized, vector_size=EMB_DIM, window=5, min_count=1, workers=4
    )
    return model


def _prepare_dl_data(texts, y_int):
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    seqs = tokenizer.texts_to_sequences(texts)
    pads = pad_sequences(seqs, maxlen=MAX_LEN)
    y_cat = to_categorical(y_int)

    # Stratified split using integer labels
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train_int, y_test_int = train_test_split(
        pads, y_int, test_size=0.2, random_state=42, stratify=y_int
    )
    y_train = to_categorical(y_train_int, num_classes=y_cat.shape[1])
    y_test = to_categorical(y_test_int, num_classes=y_cat.shape[1])

    return tokenizer, X_train, X_test, y_train, y_test, y_test_int


def train_and_select_best(
    csv_path: str, model_dir: str = "models"
) -> Tuple[ModelMetrics, Dict]:
    """
    Train all models and save ONLY the best-performing model and tokenizer.
    Returns best model metrics and a dict with all model scores.
    """
    os.makedirs(model_dir, exist_ok=True)

    df, y_int, label_encoder = load_and_label_dataset(csv_path)
    texts = df["review description"].tolist()

    # Train Word2Vec (methodology only, not strictly required downstream)
    _ = _train_word2vec(df["review description"].tolist())

    # --- Classical ML models ---
    X_train_vec, X_test_vec, y_train_ml, y_test_ml, tfidf = make_classical_splits(
        texts, y_int
    )

    metrics: Dict[str, ModelMetrics] = {}

    nb = MultinomialNB()
    nb.fit(X_train_vec, y_train_ml)
    nb_pred = nb.predict(X_test_vec)
    acc, f1 = evaluate_predictions(y_test_ml, nb_pred)
    metrics["Naive Bayes"] = ModelMetrics("Naive Bayes", acc, f1, "ml")

    lr = LogisticRegression(max_iter=200)
    lr.fit(X_train_vec, y_train_ml)
    lr_pred = lr.predict(X_test_vec)
    acc, f1 = evaluate_predictions(y_test_ml, lr_pred)
    metrics["Logistic Regression"] = ModelMetrics("Logistic Regression", acc, f1, "ml")

    svm = LinearSVC()
    svm.fit(X_train_vec, y_train_ml)
    svm_pred = svm.predict(X_test_vec)
    acc, f1 = evaluate_predictions(y_test_ml, svm_pred)
    metrics["SVM"] = ModelMetrics("SVM", acc, f1, "ml")

    # --- Deep Learning models ---
    tokenizer, X_train, X_test, y_train, y_test, y_test_int = _prepare_dl_data(
        texts, y_int
    )
    num_classes = y_train.shape[1]

    def _train_dl_model(builder, name: str):
        model = builder(MAX_WORDS, MAX_LEN, EMB_DIM, num_classes)
        model.fit(
            X_train,
            y_train,
            validation_data=(X_test, y_test),
            epochs=5,
            batch_size=64,
            verbose=0,
        )
        probs = model.predict(X_test, verbose=0)
        preds = np.argmax(probs, axis=1)
        acc_dl, f1_dl = evaluate_predictions(y_test_int, preds)
        metrics[name] = ModelMetrics(name, acc_dl, f1_dl, "dl")
        return model

    cnn_model = _train_dl_model(build_cnn_model, "CNN")
    lstm_model = _train_dl_model(build_lstm_model, "LSTM")
    bilstm_model = _train_dl_model(build_bilstm_model, "BiLSTM")
    cnn_lstm_model = _train_dl_model(build_cnn_lstm_model, "CNN+LSTM")

    attn_model, attn_layer = build_attention_lstm_model(
        MAX_WORDS, MAX_LEN, EMB_DIM, num_classes
    )
    attn_model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=5,
        batch_size=64,
        verbose=0,
    )
    attn_probs = attn_model.predict(X_test, verbose=0)
    attn_preds = np.argmax(attn_probs, axis=1)
    acc_attn, f1_attn = evaluate_predictions(y_test_int, attn_preds)
    metrics["Attention-LSTM"] = ModelMetrics(
        "Attention-LSTM", acc_attn, f1_attn, "dl"
    )

    # --- Choose best by F1, then by accuracy; tie-breaker: prefer Attention-LSTM ---
    best = None
    for m in metrics.values():
        if best is None:
            best = m
            continue
        if m.f1 > best.f1 or (m.f1 == best.f1 and m.accuracy > best.accuracy):
            best = m

    if best and best.name != "Attention-LSTM":
        # If metrics tie within small epsilon, prefer Attention-LSTM as per paper
        eps = 1e-4
        attn = metrics["Attention-LSTM"]
        if abs(attn.f1 - best.f1) < eps and abs(attn.accuracy - best.accuracy) < eps:
            best = attn

    # --- Persist ONLY the best model + tokenizer/encoder ---
    model_path = os.path.join(model_dir, "best_model.h5")
    artifacts = {
        "label_encoder_path": os.path.join(model_dir, "label_encoder.pkl"),
        "tokenizer_path": os.path.join(model_dir, "tokenizer.pkl"),
        "metrics_path": os.path.join(model_dir, "model_info.json"),
        "model_path": model_path,
        "max_words": MAX_WORDS,
        "max_len": MAX_LEN,
    }

    # Save label encoder
    with open(artifacts["label_encoder_path"], "wb") as f:
        pickle.dump(label_encoder, f)

    # Save tokenizer (used for DL models; harmless for ML)
    with open(artifacts["tokenizer_path"], "wb") as f:
        pickle.dump(tokenizer, f)

    # Save best model
    if best.name == "CNN":
        cnn_model.save(model_path)
    elif best.name == "LSTM":
        lstm_model.save(model_path)
    elif best.name == "BiLSTM":
        bilstm_model.save(model_path)
    elif best.name == "CNN+LSTM":
        cnn_lstm_model.save(model_path)
    elif best.name == "Attention-LSTM":
        attn_model.save(model_path)
    elif best.type == "ml":
        # Fallback: save an ML model with TF-IDF
        ml_model = {"Naive Bayes": nb, "Logistic Regression": lr, "SVM": svm}[best.name]
        with open(model_path.replace(".h5", ".pkl"), "wb") as f:
            pickle.dump({"model": ml_model, "tfidf": tfidf}, f)
        artifacts["model_path"] = model_path.replace(".h5", ".pkl")

    # Save metrics as JSON
    metrics_payload = {
        "best_model": asdict(best),
        "all_models": {name: asdict(m) for name, m in metrics.items()},
        "max_words": MAX_WORDS,
        "max_len": MAX_LEN,
    }
    with open(artifacts["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return best, metrics_payload

