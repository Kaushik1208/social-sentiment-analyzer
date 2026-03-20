"""
analyze.py
----------
Bulk analysis utilities: runs predictions over a DataFrame and computes
summary statistics. Used by app.py for dashboard charts and tables.

Usage (standalone):
    python src/analyze.py
    python src/analyze.py --data data/data.csv --model model.pkl
"""

import argparse
import os
import sys

import pandas as pd

# Allow running from project root or from src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import is_model_available, predict_batch

SENTIMENT_COLORS = {
    "positive": "#639922",
    "negative": "#E24B4A",
    "neutral":  "#888780",
    "mixed":    "#BA7517",
}

SENTIMENT_EMOJIS = {
    "positive": "😊",
    "negative": "😠",
    "neutral":  "😐",
    "mixed":    "🤔",
}


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def analyze_dataframe(df: pd.DataFrame, model_path: str = "model.pkl") -> pd.DataFrame:
    """Run batch predictions on a DataFrame with a 'text' column.

    Adds columns: predicted_label, confidence, prob_positive,
                  prob_negative, prob_neutral, prob_mixed
    """
    if "text" not in df.columns:
        raise ValueError("DataFrame must have a 'text' column.")

    texts = df["text"].fillna("").tolist()
    results = predict_batch(texts, model_path)

    df = df.copy()
    df["predicted_label"] = [r["label"] for r in results]
    df["confidence"]      = [round(r["confidence"] * 100, 1) for r in results]

    all_labels = ["positive", "negative", "neutral", "mixed"]
    for lbl in all_labels:
        df[f"prob_{lbl}"] = [round(r["probabilities"].get(lbl, 0.0) * 100, 1) for r in results]

    return df


def load_and_analyze(data_path: str, model_path: str = "model.pkl") -> pd.DataFrame:
    """Convenience: load CSV → validate → analyze → return enriched DataFrame."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    df = pd.read_csv(data_path)
    if "text" not in df.columns:
        raise ValueError(f"CSV must contain a 'text' column. Found: {list(df.columns)}")
    df = df.dropna(subset=["text"])
    return analyze_dataframe(df, model_path)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def sentiment_summary(df: pd.DataFrame) -> dict:
    """Return overall sentiment counts and percentages."""
    counts = df["predicted_label"].value_counts().to_dict()
    total  = len(df)
    pcts   = {k: round(v / total * 100, 1) for k, v in counts.items()}
    return {
        "counts": counts,
        "percentages": pcts,
        "total": total,
        "dominant": max(counts, key=counts.get) if counts else "neutral",
    }


def platform_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cross-tab of platform × predicted_label (counts)."""
    if "platform" not in df.columns:
        return pd.DataFrame()
    ct = pd.crosstab(df["platform"], df["predicted_label"])
    # Ensure all sentiment columns present
    for lbl in ["positive", "negative", "neutral", "mixed"]:
        if lbl not in ct.columns:
            ct[lbl] = 0
    return ct[["positive", "negative", "neutral", "mixed"]]


def top_posts(df: pd.DataFrame, label: str, n: int = 5) -> pd.DataFrame:
    """Return top-n highest-confidence posts for a given label."""
    filtered = df[df["predicted_label"] == label].copy()
    filtered = filtered.sort_values("confidence", ascending=False)
    cols = [c for c in ["text", "platform", "confidence"] if c in filtered.columns]
    return filtered[cols].head(n).reset_index(drop=True)


def confidence_stats(df: pd.DataFrame) -> dict:
    """Return mean/min/max confidence across all predictions."""
    return {
        "mean":   round(df["confidence"].mean(), 1),
        "min":    round(df["confidence"].min(),  1),
        "max":    round(df["confidence"].max(),  1),
        "median": round(df["confidence"].median(), 1),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bulk sentiment analysis over a CSV file")
    parser.add_argument("--data",  default="data/data.csv", help="Path to CSV")
    parser.add_argument("--model", default="model.pkl",     help="Path to model.pkl")
    args = parser.parse_args()

    if not is_model_available(args.model):
        print(f"[analyze] Model not found at '{args.model}'. Run `python src/train.py` first.")
        sys.exit(1)

    print(f"[analyze] Loading data from '{args.data}'...")
    df = load_and_analyze(args.data, args.model)

    summary = sentiment_summary(df)
    print(f"\n[analyze] Total posts: {summary['total']}")
    print("[analyze] Sentiment breakdown:")
    for lbl, cnt in summary["counts"].items():
        pct = summary["percentages"][lbl]
        print(f"  {SENTIMENT_EMOJIS.get(lbl, '')} {lbl:<10} {cnt:>3} posts  ({pct}%)")

    conf = confidence_stats(df)
    print(f"\n[analyze] Confidence — mean: {conf['mean']}%  min: {conf['min']}%  max: {conf['max']}%")

    pb = platform_breakdown(df)
    if not pb.empty:
        print("\n[analyze] Platform breakdown:")
        print(pb.to_string())

    print("\n[analyze] Sample predictions:")
    sample_cols = [c for c in ["text", "predicted_label", "confidence"] if c in df.columns]
    print(df[sample_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
