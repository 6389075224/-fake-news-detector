"""
train.py
--------
Full training pipeline for the Fake News Detector.

Steps:
  1. Load and preprocess the dataset
  2. TF-IDF feature extraction
  3. Train / test split
  4. Logistic Regression training
  5. Evaluation (accuracy, precision, recall, F1, confusion matrix, ROC-AUC)
  6. Save model artefacts (vectoriser + classifier) with joblib
  7. Generate and save all evaluation charts

Run:
    python train.py
"""

import os
import sys
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ── Add project root to path so utils can be imported ─────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessor import clean_text

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "news_dataset.csv")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
CHARTS_DIR  = os.path.join(BASE_DIR, "charts")

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
REAL_COLOR = "#2ecc71"   # green
FAKE_COLOR = "#e74c3c"   # red
ACCENT     = "#3498db"   # blue
BG_COLOR   = "#f8f9fa"


# ══════════════════════════════════════════════════════════════════════════════
# 1. Data loading & preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess(path: str) -> pd.DataFrame:
    print("\n[1] Loading dataset …")
    df = pd.read_csv(path)
    print(f"    Loaded {len(df):,} articles  |  columns: {list(df.columns)}")

    # Encode labels
    df["label_enc"] = (df["label"].str.upper() == "FAKE").astype(int)  # 1=FAKE, 0=REAL

    print("[1] Cleaning text …")
    df["clean_text"] = df["text"].apply(clean_text)

    # Drop empty
    before = len(df)
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)
    print(f"    Removed {before - len(df)} empty rows after cleaning.")
    print(f"    Final dataset: {len(df):,} articles\n")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. TF-IDF vectorisation
# ══════════════════════════════════════════════════════════════════════════════

def build_tfidf(max_features: int = 10_000, ngram_range=(1, 2)) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,      # apply log(tf) scaling
        min_df=2,               # ignore very rare terms
        max_df=0.95,            # ignore near-universal terms
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3. Model training
# ══════════════════════════════════════════════════════════════════════════════

def train_model(X_train, y_train) -> LogisticRegression:
    print("[3] Training Logistic Regression classifier …")
    clf = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )
    clf.fit(X_train, y_train)
    print("    Training complete.\n")
    return clf


# ══════════════════════════════════════════════════════════════════════════════
# 4. Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(clf, X_test, y_test, class_names=("REAL", "FAKE")) -> dict:
    print("[4] Evaluating model …")
    y_pred  = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy" : round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall"   : round(recall_score(y_test, y_pred), 4),
        "f1_score" : round(f1_score(y_test, y_pred), 4),
    }
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    metrics["roc_auc"] = round(auc(fpr, tpr), 4)

    print(f"\n    Accuracy  : {metrics['accuracy']:.4f}")
    print(f"    Precision : {metrics['precision']:.4f}")
    print(f"    Recall    : {metrics['recall']:.4f}")
    print(f"    F1 Score  : {metrics['f1_score']:.4f}")
    print(f"    ROC-AUC   : {metrics['roc_auc']:.4f}")
    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    metrics["_extras"] = {
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# 5. Visualisations
# ══════════════════════════════════════════════════════════════════════════════

def _set_style(ax, title, xlabel=None, ylabel=None):
    ax.set_facecolor(BG_COLOR)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12, color="#2c3e50")
    if xlabel: ax.set_xlabel(xlabel, fontsize=11)
    if ylabel: ax.set_ylabel(ylabel, fontsize=11)
    ax.spines[["top","right"]].set_visible(False)


def plot_label_distribution(df: pd.DataFrame):
    counts = df["label"].str.upper().value_counts()
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="white")
    bars = ax.bar(counts.index, counts.values,
                  color=[REAL_COLOR if l == "REAL" else FAKE_COLOR for l in counts.index],
                  width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=12)
    _set_style(ax, "Dataset Label Distribution", "Category", "Number of Articles")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "01_label_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [chart] Saved → {path}")


def plot_article_length(df: pd.DataFrame):
    df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    for label, color in [("REAL", REAL_COLOR), ("FAKE", FAKE_COLOR)]:
        subset = df[df["label"].str.upper() == label]["word_count"]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=label, edgecolor="white")
    _set_style(ax, "Article Length Distribution (Word Count)", "Word Count", "Frequency")
    ax.legend(fontsize=11)
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "02_article_length.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [chart] Saved → {path}")


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["REAL", "FAKE"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold", pad=12, color="#2c3e50")
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "03_confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [chart] Saved → {path}")


def plot_roc_curve(fpr, tpr, roc_auc):
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="white")
    ax.plot(fpr, tpr, color=ACCENT, lw=2.5, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#bdc3c7", lw=1.5, linestyle="--", label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.08, color=ACCENT)
    _set_style(ax, "ROC Curve — Fake News Detector",
               "False Positive Rate", "True Positive Rate")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "04_roc_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [chart] Saved → {path}")


def plot_metrics_bar(metrics: dict):
    names  = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    values = [metrics["accuracy"], metrics["precision"],
              metrics["recall"],   metrics["f1_score"], metrics["roc_auc"]]
    colors = [REAL_COLOR, ACCENT, "#9b59b6", "#e67e22", "#1abc9c"]
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    bars = ax.bar(names, values, color=colors, width=0.55, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    _set_style(ax, "Model Performance Metrics", "Metric", "Score")
    ax.set_ylim(0, 1.12)
    ax.axhline(y=1.0, color="#bdc3c7", linestyle="--", linewidth=1)
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "05_metrics_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [chart] Saved → {path}")


def plot_top_features(vectorizer: TfidfVectorizer, clf: LogisticRegression, top_n: int = 15):
    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[0]
    # Top FAKE features (highest positive coef) and REAL features (most negative)
    top_fake_idx = np.argsort(coefs)[-top_n:][::-1]
    top_real_idx = np.argsort(coefs)[:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")
    for ax, idx, color, title in [
        (axes[0], top_fake_idx, FAKE_COLOR, f"Top {top_n} FAKE Indicator Terms"),
        (axes[1], top_real_idx, REAL_COLOR, f"Top {top_n} REAL Indicator Terms"),
    ]:
        terms  = feature_names[idx]
        scores = np.abs(coefs[idx])
        ax.barh(terms[::-1], scores[::-1], color=color, edgecolor="white")
        _set_style(ax, title, "Coefficient Magnitude", "Term")
        ax.set_facecolor(BG_COLOR)

    fig.suptitle("Most Influential TF-IDF Features", fontsize=15, fontweight="bold",
                 color="#2c3e50", y=1.01)
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "06_top_features.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [chart] Saved → {path}")


def plot_cross_val(clf_pipeline, X_raw, y):
    print("    Running 5-fold cross-validation …")
    scores = cross_val_score(clf_pipeline, X_raw, y, cv=5, scoring="accuracy")
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    folds = [f"Fold {i+1}" for i in range(len(scores))]
    bars = ax.bar(folds, scores, color=ACCENT, width=0.5, edgecolor="white")
    for bar, val in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.axhline(y=scores.mean(), color=FAKE_COLOR, linestyle="--", linewidth=2,
               label=f"Mean Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    _set_style(ax, "5-Fold Cross-Validation Accuracy", "Fold", "Accuracy")
    ax.set_ylim(max(0, scores.min() - 0.05), 1.05)
    ax.legend(fontsize=11)
    fig.tight_layout()
    path = os.path.join(CHARTS_DIR, "07_cross_validation.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    [chart] Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  FAKE NEWS DETECTOR — TRAINING PIPELINE")
    print("  Student: Bhavishya Dubey  |  Roll No: 11")
    print("=" * 60)

    # 1. Generate dataset if missing
    if not os.path.exists(DATA_PATH):
        print("\n[0] Dataset not found — generating …")
        from generate_dataset import generate_dataset
        generate_dataset(output_path=DATA_PATH)

    # 1. Load & preprocess
    df = load_and_preprocess(DATA_PATH)

    # 1b. EDA charts
    print("[EDA] Generating exploratory charts …")
    plot_label_distribution(df)
    plot_article_length(df)

    # 2. TF-IDF
    print("[2] Fitting TF-IDF vectoriser …")
    X_raw = df["clean_text"].values
    y     = df["label_enc"].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = build_tfidf()
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test  = vectorizer.transform(X_test_raw)
    print(f"    Vocabulary size : {len(vectorizer.vocabulary_):,}")
    print(f"    Train shape     : {X_train.shape}")
    print(f"    Test  shape     : {X_test.shape}\n")

    # 3. Train
    clf = train_model(X_train, y_train)

    # 4. Evaluate
    metrics = evaluate(clf, X_test, y_test)

    # 5. Charts
    print("[5] Generating evaluation charts …")
    extras = metrics.pop("_extras")
    plot_confusion_matrix(extras["y_test"], extras["y_pred"])
    plot_roc_curve(extras["fpr"], extras["tpr"], metrics["roc_auc"])
    plot_metrics_bar(metrics)
    plot_top_features(vectorizer, clf)

    # Cross-val on a small pipeline for chart
    from sklearn.pipeline import Pipeline as SKPipeline
    cv_pipeline = SKPipeline([
        ("tfidf", build_tfidf()),
        ("clf",   LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=42)),
    ])
    plot_cross_val(cv_pipeline, X_raw, y)

    # 6. Save artefacts
    print("\n[6] Saving model artefacts …")
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(clf,        os.path.join(MODEL_DIR, "logistic_regression.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"    Saved → {MODEL_DIR}/tfidf_vectorizer.pkl")
    print(f"    Saved → {MODEL_DIR}/logistic_regression.pkl")
    print(f"    Saved → {MODEL_DIR}/metrics.json")

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE ✓")
    print(f"  Final Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Final F1 Score : {metrics['f1_score']:.4f}")
    print(f"  Final ROC-AUC  : {metrics['roc_auc']:.4f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
