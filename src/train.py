"""
train.py
--------
Trains a sentiment classification model on data/data.csv and saves it as model.pkl.

Usage:
    python src/train.py
    python src/train.py --data data/data.csv --output model.pkl
"""

import argparse
import os
import pickle
import warnings

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

LABEL_MAP = {"positive": 0, "negative": 1, "neutral": 2, "mixed": 3}
LABEL_INV = {v: k for k, v in LABEL_MAP.items()}


def load_data(path: str) -> pd.DataFrame:
    """Load and validate the CSV dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}. Found: {set(df.columns)}")
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].str.lower().str.strip()
    df = df[df["label"].isin(LABEL_MAP.keys())]
    print(f"[train] Loaded {len(df)} rows from '{path}'")
    print(f"[train] Label distribution:\n{df['label'].value_counts().to_string()}\n")
    return df


def build_pipeline() -> Pipeline:
    """Build a TF-IDF + Logistic Regression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10_000,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\b[a-zA-Z]{2,}\b",
        )),
        ("clf", LogisticRegression(
            max_iter=500,
            C=1.0,
            solver="lbfgs",
            multi_class="auto",
            random_state=42,
        )),
    ])


def train(data_path: str, output_path: str) -> None:
    """Full training pipeline: load → split → train → evaluate → save."""
    df = load_data(data_path)

    X = df["text"].tolist()
    y = df["label"].tolist()

    # If not enough data for a split, train on all
    from collections import Counter
    min_class_count = min(Counter(y).values())

    if len(df) < 10:
        print("[train] Small dataset — training on all samples (no test split).")
        pipeline = build_pipeline()
        pipeline.fit(X, y)
        test_report = "N/A (dataset too small for split)"
    else:
        # stratify requires every class to have >= 2 samples
        use_stratify = min_class_count >= 2
        if not use_stratify:
            print("[train] Warning: some classes have < 2 samples — skipping stratified split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if use_stratify else None
        )
        print(f"[train] Train: {len(X_train)} | Test: {len(X_test)}")

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        test_report = classification_report(y_test, y_pred)
        print("[train] Classification report:")
        print(test_report)

    # Persist model
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump({"pipeline": pipeline, "label_map": LABEL_MAP, "label_inv": LABEL_INV}, f)

    print(f"[train] Model saved → '{output_path}'")


def main():
    parser = argparse.ArgumentParser(description="Train sentiment classifier")
    parser.add_argument("--data", default="data/data.csv", help="Path to training CSV")
    parser.add_argument("--output", default="model.pkl", help="Output path for model pickle")
    args = parser.parse_args()
    train(args.data, args.output)


if __name__ == "__main__":
    main()
