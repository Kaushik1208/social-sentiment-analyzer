"""
predict.py
----------
Loads model.pkl and exposes helper functions used by both analyze.py and app.py.

Usage (standalone):
    python src/predict.py "This product is amazing!"
    python src/predict.py "Terrible service" --model model.pkl
"""

import argparse
import os
import pickle
from typing import Dict, List

MODEL_PATH_DEFAULT = "model.pkl"

_model_cache: dict = {}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str = MODEL_PATH_DEFAULT) -> dict:
    """Load and cache the trained model from disk."""
    if model_path in _model_cache:
        return _model_cache[model_path]
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: '{model_path}'. "
            "Run `python src/train.py` first to generate it."
        )
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    _model_cache[model_path] = data
    return data


def is_model_available(model_path: str = MODEL_PATH_DEFAULT) -> bool:
    """Return True if the model file exists."""
    return os.path.exists(model_path)


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict_single(text: str, model_path: str = MODEL_PATH_DEFAULT) -> Dict:
    """Predict sentiment for a single text string.

    Returns a dict with keys:
        label (str), probabilities (dict[str, float]), confidence (float)
    """
    data = load_model(model_path)
    pipeline = data["pipeline"]
    label_inv = data["label_inv"]

    proba = pipeline.predict_proba([text])[0]
    classes = pipeline.classes_
    prob_dict = {c: round(float(p), 4) for c, p in zip(classes, proba)}
    predicted_label = max(prob_dict, key=prob_dict.get)
    confidence = prob_dict[predicted_label]

    return {
        "label": predicted_label,
        "probabilities": prob_dict,
        "confidence": confidence,
    }


def predict_batch(texts: List[str], model_path: str = MODEL_PATH_DEFAULT) -> List[Dict]:
    """Predict sentiment for a list of text strings."""
    return [predict_single(t, model_path) for t in texts]


def predict_with_meta(
    text: str,
    platform: str = "Unknown",
    model_path: str = MODEL_PATH_DEFAULT,
) -> Dict:
    """Predict and attach metadata (platform, truncated text)."""
    result = predict_single(text, model_path)
    result["text"] = text
    result["platform"] = platform
    result["text_preview"] = text[:120] + ("…" if len(text) > 120 else "")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run sentiment prediction on text")
    parser.add_argument("text", nargs="?", default=None, help="Text to classify")
    parser.add_argument("--model", default=MODEL_PATH_DEFAULT, help="Path to model.pkl")
    args = parser.parse_args()

    if args.text is None:
        samples = [
            "I absolutely love this product!",
            "This is the worst experience ever.",
            "It was okay, nothing special.",
        ]
        print("[predict] No text provided — running on sample inputs:\n")
        for s in samples:
            res = predict_with_meta(s, model_path=args.model)
            print(f"  Text      : {res['text']}")
            print(f"  Sentiment : {res['label']} ({res['confidence']*100:.1f}% confidence)")
            print(f"  All probs : {res['probabilities']}\n")
    else:
        res = predict_with_meta(args.text, model_path=args.model)
        print(f"Text      : {res['text']}")
        print(f"Sentiment : {res['label']} ({res['confidence']*100:.1f}% confidence)")
        print(f"All probs : {res['probabilities']}")


if __name__ == "__main__":
    main()
