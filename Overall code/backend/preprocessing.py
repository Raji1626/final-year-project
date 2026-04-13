import re
from typing import List, Tuple

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# Ensure stopwords are available
try:
    _ = stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Basic text cleaning similar to the notebook:
    - lowercase
    - remove non-letters
    - remove stopwords
    """
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = [w for w in text.split() if w and w not in STOP_WORDS]
    return " ".join(tokens)


def map_rating_to_sentiment(r: float) -> str:
    """
    Map 1–5 rating into sentiment categories as in the notebook.
    """
    try:
        r_val = float(r)
    except (TypeError, ValueError):
        return "neutral"
    if r_val <= 2:
        return "negative"
    if r_val == 3:
        return "neutral"
    return "positive"


def load_and_label_dataset(csv_path: str) -> Tuple[pd.DataFrame, np.ndarray, LabelEncoder]:
    """
    Load CSV dataset and produce:
    - cleaned 'review description'
    - labels (encoded)
    - fitted LabelEncoder
    """
    df = pd.read_csv(csv_path)

    if "review description" not in df.columns:
        raise ValueError("CSV must contain a 'review description' column.")

    # Clean text
    df["review description"] = df["review description"].apply(clean_text)
    df = df.dropna(subset=["review description"])

    # Determine raw sentiment labels
    if "sentiment" in df.columns:
        raw_labels = df["sentiment"]
    elif "reviewer rating" in df.columns:
        raw_labels = df["reviewer rating"].apply(map_rating_to_sentiment)
    else:
        raise ValueError(
            "Dataset must contain either 'sentiment' or 'reviewer rating' column."
        )

    enc = LabelEncoder()
    y = enc.fit_transform(raw_labels)

    return df, y, enc


def make_classical_splits(
    texts: List[str],
    y: np.ndarray,
    max_features: int = 5000,
) -> Tuple:
    """
    Prepare TF-IDF features and train/test split for classical ML models.
    """
    tfidf = TfidfVectorizer(max_features=max_features)
    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_vec = tfidf.fit_transform(X_train_texts)
    X_test_vec = tfidf.transform(X_test_texts)
    return X_train_vec, X_test_vec, y_train, y_test, tfidf


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[float, float]:
    """
    Return (accuracy, macro_f1).
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return acc, f1

