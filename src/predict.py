"""Classify SMS messages with the trained spam classifier.

Usage:
    python src/predict.py "WINNER!! Claim your free prize now"
    echo "See you at 6?" | python src/predict.py
"""

import sys
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "spam_classifier.joblib"


def load_model(path=MODEL_PATH):
    if not path.exists():
        sys.exit(f"Model not found at {path}. Run `python src/train.py` first.")
    return joblib.load(path)


def classify(model, messages):
    return ["spam" if p == 1 else "ham" for p in model.predict(messages)]


def main():
    messages = sys.argv[1:] or [line.strip() for line in sys.stdin if line.strip()]
    if not messages:
        sys.exit(__doc__)
    model = load_model()
    for msg, label in zip(messages, classify(model, messages)):
        print(f"{label:>4}  {msg}")


if __name__ == "__main__":
    main()
