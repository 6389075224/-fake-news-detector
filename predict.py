"""
predict.py
----------
Command-line utility for predicting a single news article.

Usage:
    python predict.py "YOUR NEWS TEXT HERE"

    python predict.py  (interactive mode — prompts for input)
"""

import os
import sys
import json
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from preprocessor import clean_text

MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_model():
    vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    clf_path = os.path.join(MODEL_DIR, "logistic_regression.pkl")
    if not os.path.exists(vec_path) or not os.path.exists(clf_path):
        raise FileNotFoundError(
            "Model not found. Please run  python train.py  first."
        )
    return joblib.load(vec_path), joblib.load(clf_path)


def predict_article(text: str, vectorizer, clf) -> dict:
    cleaned  = clean_text(text)
    features = vectorizer.transform([cleaned])
    pred     = clf.predict(features)[0]
    proba    = clf.predict_proba(features)[0]
    return {
        "label"      : "FAKE" if pred == 1 else "REAL",
        "confidence" : round(float(max(proba)) * 100, 2),
        "real_prob"  : round(float(proba[0]) * 100, 2),
        "fake_prob"  : round(float(proba[1]) * 100, 2),
    }


def print_result(result: dict, text: str):
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  INPUT  : {text[:80]}{'…' if len(text) > 80 else ''}")
    print(f"{bar}")
    icon = "✅" if result["label"] == "REAL" else "⚠️"
    print(f"  VERDICT    : {icon} {result['label']}")
    print(f"  CONFIDENCE : {result['confidence']}%")
    print(f"  Real prob  : {result['real_prob']}%")
    print(f"  Fake prob  : {result['fake_prob']}%")
    print(f"{bar}\n")


def main():
    vectorizer, clf = load_model()

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        result = predict_article(text, vectorizer, clf)
        print_result(result, text)
    else:
        print("\n🔍 Fake News Detector — Interactive Mode")
        print("   Type a news article or headline and press Enter.")
        print("   Type 'quit' or 'exit' to stop.\n")
        while True:
            text = input("📰 Enter article text: ").strip()
            if text.lower() in {"quit", "exit", "q"}:
                print("Goodbye!\n")
                break
            if not text:
                print("   (no text entered, try again)\n")
                continue
            result = predict_article(text, vectorizer, clf)
            print_result(result, text)


if __name__ == "__main__":
    main()
