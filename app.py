"""
app.py  —  Fake News Detector · Redesigned UI
----------------------------------------------
A visually unique dark sci-fi / neural interface aesthetic.
Run:  streamlit run app.py
"""

import os
import sys
import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from preprocessor import clean_text

MODEL_DIR  = os.path.join(BASE_DIR, "models")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
DATA_PATH  = os.path.join(BASE_DIR, "data", "news_dataset.csv")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NEXUS · Fake News Detector",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Unique CSS: Dark Sci-Fi / Neural Network Aesthetic ─────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;800;900&family=Rajdhani:wght@300;400;500;600&family=Share+Tech+Mono&display=swap');

/* ── Global Reset ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp {
    background: #020408 !important;
    color: #c8d8e8 !important;
    font-family: 'Rajdhani', sans-serif !important;
}

/* ── Animated Grid Background ── */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        linear-gradient(rgba(0,255,200,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,255,200,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
    animation: gridPulse 8s ease-in-out infinite;
}
@keyframes gridPulse {
    0%, 100% { opacity: 0.4; }
    50% { opacity: 1; }
}

/* ── Scanline overlay ── */
.stApp::after {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0,0,0,0.08) 2px,
        rgba(0,0,0,0.08) 4px
    );
    pointer-events: none;
    z-index: 0;
}

/* ── Main content ── */
.block-container {
    position: relative;
    z-index: 1;
    padding: 1.5rem 2rem !important;
    max-width: 1300px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020810 0%, #030d1a 100%) !important;
    border-right: 1px solid rgba(0,255,200,0.15) !important;
}
[data-testid="stSidebar"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00ffc8, transparent);
    animation: scanHorizontal 3s ease-in-out infinite;
}
@keyframes scanHorizontal {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}

/* ── Hero Header ── */
.nexus-header {
    text-align: center;
    padding: 2rem 0 1.5rem;
    position: relative;
}
.nexus-logo {
    font-family: 'Orbitron', monospace;
    font-size: 3.8rem;
    font-weight: 900;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    background: linear-gradient(135deg, #00ffc8 0%, #00a8ff 50%, #ff00aa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    filter: drop-shadow(0 0 30px rgba(0,255,200,0.4));
    animation: logoPulse 4s ease-in-out infinite;
    line-height: 1.1;
}
@keyframes logoPulse {
    0%, 100% { filter: drop-shadow(0 0 20px rgba(0,255,200,0.3)); }
    50% { filter: drop-shadow(0 0 50px rgba(0,255,200,0.7)); }
}
.nexus-tagline {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.85rem;
    color: rgba(0,255,200,0.6);
    letter-spacing: 0.4em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}
.nexus-divider {
    width: 100%;
    height: 1px;
    background: linear-gradient(90deg, transparent 0%, #00ffc8 30%, #00a8ff 70%, transparent 100%);
    margin: 1.5rem 0;
    position: relative;
}
.nexus-divider::after {
    content: '◆';
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    color: #00ffc8;
    font-size: 10px;
    background: #020408;
    padding: 0 8px;
}

/* ── Nav Tabs (radio) ── */
[data-testid="stRadio"] > div {
    flex-direction: row !important;
    gap: 8px;
}
[data-testid="stRadio"] label {
    font-family: 'Orbitron', monospace !important;
    font-size: 0.65rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.15em !important;
    padding: 8px 16px !important;
    border: 1px solid rgba(0,255,200,0.2) !important;
    border-radius: 2px !important;
    background: rgba(0,255,200,0.03) !important;
    color: rgba(0,255,200,0.6) !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
}
[data-testid="stRadio"] label:hover {
    border-color: rgba(0,255,200,0.6) !important;
    background: rgba(0,255,200,0.08) !important;
    color: #00ffc8 !important;
}

/* ── Input Terminal ── */
.terminal-wrapper {
    position: relative;
    margin: 1.5rem 0;
}
.terminal-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #00ffc8;
    letter-spacing: 0.2em;
    margin-bottom: 8px;
    text-transform: uppercase;
}
.terminal-label::before { content: '> '; opacity: 0.6; }

textarea {
    background: rgba(0,20,15,0.8) !important;
    border: 1px solid rgba(0,255,200,0.25) !important;
    border-radius: 4px !important;
    color: #a0e8d0 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.9rem !important;
    padding: 16px !important;
    transition: border-color 0.3s, box-shadow 0.3s !important;
    caret-color: #00ffc8 !important;
}
textarea:focus {
    border-color: #00ffc8 !important;
    box-shadow: 0 0 20px rgba(0,255,200,0.15), inset 0 0 20px rgba(0,255,200,0.03) !important;
    outline: none !important;
}
textarea::placeholder { color: rgba(0,255,200,0.25) !important; }

/* ── Buttons ── */
.stButton > button {
    font-family: 'Orbitron', monospace !important;
    font-size: 0.65rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    border-radius: 3px !important;
    transition: all 0.25s !important;
    position: relative !important;
    overflow: hidden !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00ffc8, #00a8ff) !important;
    color: #020408 !important;
    border: none !important;
    box-shadow: 0 0 25px rgba(0,255,200,0.35) !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 0 50px rgba(0,255,200,0.6) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:not([kind="primary"]) {
    background: transparent !important;
    color: rgba(0,255,200,0.6) !important;
    border: 1px solid rgba(0,255,200,0.25) !important;
}
.stButton > button:not([kind="primary"]):hover {
    border-color: #ff4466 !important;
    color: #ff4466 !important;
    background: rgba(255,68,102,0.08) !important;
}

/* ── Verdict Cards ── */
.verdict-card {
    padding: 28px 36px;
    border-radius: 4px;
    margin: 20px 0;
    position: relative;
    overflow: hidden;
    font-family: 'Orbitron', monospace;
}
.verdict-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    opacity: 0.05;
    background: repeating-linear-gradient(
        45deg,
        rgba(255,255,255,0.1) 0px,
        rgba(255,255,255,0.1) 1px,
        transparent 1px,
        transparent 20px
    );
}
.verdict-real {
    background: rgba(0,255,100,0.05);
    border: 1px solid rgba(0,255,100,0.4);
    box-shadow: 0 0 40px rgba(0,255,100,0.1), inset 0 0 40px rgba(0,255,100,0.02);
}
.verdict-fake {
    background: rgba(255,60,80,0.05);
    border: 1px solid rgba(255,60,80,0.4);
    box-shadow: 0 0 40px rgba(255,60,80,0.1), inset 0 0 40px rgba(255,60,80,0.02);
}
.verdict-label {
    font-size: 0.6rem;
    letter-spacing: 0.4em;
    opacity: 0.7;
    margin-bottom: 6px;
    text-transform: uppercase;
}
.verdict-text {
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: 0.15em;
}
.verdict-real .verdict-text { color: #00ff64; text-shadow: 0 0 20px rgba(0,255,100,0.5); }
.verdict-fake .verdict-text { color: #ff3c50; text-shadow: 0 0 20px rgba(255,60,80,0.5); }
.verdict-confidence {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.9rem;
    margin-top: 8px;
    opacity: 0.8;
}

/* ── Stat Panels ── */
.stat-panel {
    background: rgba(0,255,200,0.03);
    border: 1px solid rgba(0,255,200,0.12);
    border-radius: 4px;
    padding: 20px 16px;
    text-align: center;
    position: relative;
    transition: border-color 0.3s, box-shadow 0.3s;
}
.stat-panel:hover {
    border-color: rgba(0,255,200,0.35);
    box-shadow: 0 0 20px rgba(0,255,200,0.08);
}
.stat-panel::before {
    content: '';
    position: absolute;
    top: 0; left: 10%; right: 10%;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,255,200,0.5), transparent);
}
.stat-value {
    font-family: 'Orbitron', monospace;
    font-size: 1.6rem;
    font-weight: 800;
    color: #00ffc8;
    text-shadow: 0 0 15px rgba(0,255,200,0.4);
}
.stat-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: rgba(0,255,200,0.5);
    text-transform: uppercase;
    margin-top: 4px;
}

/* ── Section Headers ── */
.section-header {
    font-family: 'Orbitron', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.35em;
    text-transform: uppercase;
    color: rgba(0,255,200,0.7);
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 12px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(0,255,200,0.3), transparent);
}

/* ── Sample Pills ── */
.sample-container {
    display: flex;
    gap: 12px;
    margin: 12px 0;
}
.sample-pill {
    padding: 8px 20px;
    border-radius: 2px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    cursor: pointer;
    transition: all 0.2s;
    border: 1px solid;
}
.sample-real {
    border-color: rgba(0,255,100,0.3);
    color: rgba(0,255,100,0.7);
    background: rgba(0,255,100,0.04);
}
.sample-fake {
    border-color: rgba(255,60,80,0.3);
    color: rgba(255,60,80,0.7);
    background: rgba(255,60,80,0.04);
}

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: rgba(0,255,200,0.03) !important;
    border: 1px solid rgba(0,255,200,0.12) !important;
    border-radius: 4px !important;
    padding: 16px !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Orbitron', monospace !important;
    color: #00ffc8 !important;
    font-size: 1.3rem !important;
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    font-family: 'Share Tech Mono', monospace !important;
    color: rgba(0,255,200,0.5) !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(0,255,200,0.02) !important;
    border: 1px solid rgba(0,255,200,0.12) !important;
    border-radius: 4px !important;
}
[data-testid="stExpander"] summary {
    font-family: 'Share Tech Mono', monospace !important;
    color: rgba(0,255,200,0.6) !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.15em !important;
}

/* ── Sidebar elements ── */
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown li {
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 0.9rem !important;
    color: rgba(200,220,240,0.75) !important;
    line-height: 1.7 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'Orbitron', monospace !important;
    color: #00ffc8 !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
}

/* ── Progress / bar chart ── */
.prob-track {
    width: 100%;
    height: 10px;
    background: rgba(255,255,255,0.05);
    border-radius: 1px;
    margin: 6px 0;
    overflow: hidden;
    position: relative;
}
.prob-bar-real {
    height: 100%;
    background: linear-gradient(90deg, #00ff64, #00ffc8);
    box-shadow: 0 0 10px rgba(0,255,100,0.6);
    border-radius: 1px;
    transition: width 1s ease;
}
.prob-bar-fake {
    height: 100%;
    background: linear-gradient(90deg, #ff3c50, #ff8800);
    box-shadow: 0 0 10px rgba(255,60,80,0.6);
    border-radius: 1px;
    transition: width 1s ease;
}
.prob-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    margin-bottom: 4px;
}
.prob-label-real { color: #00ff64; }
.prob-label-fake { color: #ff3c50; }

/* ── Charts section ── */
.chart-card {
    background: rgba(0,255,200,0.02);
    border: 1px solid rgba(0,255,200,0.10);
    border-radius: 4px;
    padding: 16px;
    margin-bottom: 16px;
}
.chart-title {
    font-family: 'Orbitron', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.3em;
    color: rgba(0,255,200,0.5);
    text-transform: uppercase;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(0,255,200,0.08);
    padding-bottom: 8px;
}

/* ── About table ── */
table {
    border-collapse: collapse;
    width: 100%;
    font-family: 'Rajdhani', sans-serif;
}
th {
    background: rgba(0,255,200,0.08) !important;
    color: #00ffc8 !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.6rem !important;
    letter-spacing: 0.2em !important;
    padding: 12px !important;
    border: 1px solid rgba(0,255,200,0.15) !important;
    text-transform: uppercase !important;
}
td {
    padding: 10px 12px !important;
    border: 1px solid rgba(0,255,200,0.08) !important;
    color: rgba(200,220,240,0.8) !important;
    font-size: 0.9rem !important;
}
tr:hover td { background: rgba(0,255,200,0.03) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #020408; }
::-webkit-scrollbar-thumb {
    background: rgba(0,255,200,0.3);
    border-radius: 2px;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Corner decorations ── */
.corner-deco {
    position: fixed;
    width: 60px;
    height: 60px;
    pointer-events: none;
    z-index: 999;
    opacity: 0.3;
}
.corner-tl { top: 12px; left: 12px; border-top: 2px solid #00ffc8; border-left: 2px solid #00ffc8; }
.corner-tr { top: 12px; right: 12px; border-top: 2px solid #00ffc8; border-right: 2px solid #00ffc8; }
.corner-bl { bottom: 12px; left: 12px; border-bottom: 2px solid #00ffc8; border-left: 2px solid #00ffc8; }
.corner-br { bottom: 12px; right: 12px; border-bottom: 2px solid #00ffc8; border-right: 2px solid #00ffc8; }

/* ── Sidebar badge ── */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 2px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    background: rgba(0,255,200,0.1);
    border: 1px solid rgba(0,255,200,0.25);
    color: #00ffc8;
    margin: 2px;
}

/* ── Live indicator ── */
.live-indicator {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: rgba(0,255,200,0.6);
    text-transform: uppercase;
}
.live-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #00ffc8;
    box-shadow: 0 0 6px #00ffc8;
    animation: blink 1.5s ease-in-out infinite;
}
@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.1; }
}

/* ── Info row ── */
.info-row {
    display: flex;
    gap: 24px;
    flex-wrap: wrap;
    margin: 1rem 0;
}
.info-item {
    display: flex;
    flex-direction: column;
    gap: 2px;
}
.info-key {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    color: rgba(0,255,200,0.4);
    text-transform: uppercase;
}
.info-val {
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.95rem;
    font-weight: 600;
    color: rgba(200,220,240,0.9);
}
</style>

<!-- Corner decorations -->
<div class="corner-deco corner-tl"></div>
<div class="corner-deco corner-tr"></div>
<div class="corner-deco corner-bl"></div>
<div class="corner-deco corner-br"></div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Model loading
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_or_train_model():
    vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    clf_path = os.path.join(MODEL_DIR, "logistic_regression.pkl")
    met_path = os.path.join(MODEL_DIR, "metrics.json")

    if os.path.exists(vec_path) and os.path.exists(clf_path):
        vectorizer = joblib.load(vec_path)
        clf        = joblib.load(clf_path)
        with open(met_path) as f:
            metrics = json.load(f)
        return vectorizer, clf, metrics

    from generate_dataset import generate_dataset
    from train import (
        load_and_preprocess, build_tfidf, train_model, evaluate,
        plot_label_distribution, plot_article_length,
        plot_confusion_matrix, plot_roc_curve, plot_metrics_bar,
        plot_top_features, plot_cross_val
    )
    if not os.path.exists(DATA_PATH):
        generate_dataset(output_path=DATA_PATH)

    df = load_and_preprocess(DATA_PATH)
    plot_label_distribution(df)
    plot_article_length(df)

    from sklearn.model_selection import train_test_split
    X_raw = df["clean_text"].values
    y     = df["label_enc"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)
    vectorizer = build_tfidf()
    X_train = vectorizer.fit_transform(X_tr)
    X_test  = vectorizer.transform(X_te)
    clf     = train_model(X_train, y_tr)

    metrics = evaluate(clf, X_test, y_te)
    extras  = metrics.pop("_extras")
    plot_confusion_matrix(extras["y_test"], extras["y_pred"])
    plot_roc_curve(extras["fpr"], extras["tpr"], metrics["roc_auc"])
    plot_metrics_bar(metrics)
    plot_top_features(vectorizer, clf)

    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.pipeline import Pipeline
    cv_pipe = Pipeline([("tfidf", build_tfidf()),
                        ("clf",  LR(C=1.0, max_iter=1000, solver="lbfgs", random_state=42))])
    plot_cross_val(cv_pipe, X_raw, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(vectorizer, vec_path)
    joblib.dump(clf,        clf_path)
    with open(met_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return vectorizer, clf, metrics


def predict(text, vectorizer, clf):
    cleaned  = clean_text(text)
    features = vectorizer.transform([cleaned])
    pred     = clf.predict(features)[0]
    proba    = clf.predict_proba(features)[0]
    return {
        "label"      : "FAKE" if pred == 1 else "REAL",
        "confidence" : float(max(proba)),
        "fake_prob"  : float(proba[1]),
        "real_prob"  : float(proba[0]),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='padding:8px 0 20px; text-align:center;'>
        <div style='font-family:Orbitron,monospace; font-size:1.2rem; font-weight:900;
                    color:#00ffc8; letter-spacing:0.4em; text-shadow:0 0 20px rgba(0,255,200,0.5);'>
            NEXUS
        </div>
        <div style='font-family:Share Tech Mono,monospace; font-size:0.55rem;
                    color:rgba(0,255,200,0.4); letter-spacing:0.3em; margin-top:4px;'>
            NEURAL VERIFICATION SYSTEM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='live-indicator' style='justify-content:center; margin-bottom:20px;'>
        <div class='live-dot'></div>
        SYSTEM ONLINE
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        ["⚡ DETECTOR", "📡 ANALYTICS", "🔬 SYSTEM INFO"],
        index=0,
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("""
    <div style='margin:12px 0;'>
        <div style='font-family:Orbitron,monospace; font-size:0.6rem;
                    color:rgba(0,255,200,0.5); letter-spacing:0.25em;
                    text-transform:uppercase; margin-bottom:10px;'>
            OPERATOR
        </div>
        <div style='font-family:Rajdhani,sans-serif; font-size:0.95rem;
                    color:rgba(200,220,240,0.85); line-height:2;'>
            <span style='color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace;
                         font-size:0.6rem;'>ID ·</span> Bhavishya Dubey<br>
            <span style='color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace;
                         font-size:0.6rem;'>ROLL ·</span> 11<br>
            <span style='color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace;
                         font-size:0.6rem;'>GUIDE ·</span> Prof. Priyanka Brid
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div style='margin:12px 0;'>
        <div style='font-family:Orbitron,monospace; font-size:0.6rem;
                    color:rgba(0,255,200,0.5); letter-spacing:0.25em;
                    text-transform:uppercase; margin-bottom:10px;'>
            CORE MODULES
        </div>
        <span class='badge'>TF-IDF</span>
        <span class='badge'>LOGISTIC REG</span>
        <span class='badge'>SKLEARN</span>
        <span class='badge'>STREAMLIT</span>
        <span class='badge'>PYTHON</span>
        <span class='badge'>NLP</span>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Load model
# ══════════════════════════════════════════════════════════════════════════════

with st.spinner("🔄 Initialising NEXUS neural core..."):
    vectorizer, clf, metrics = load_or_train_model()


# ══════════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class='nexus-header'>
    <div class='nexus-logo'>NEXUS</div>
    <div class='nexus-tagline'>Neural Examination & Cross-reference Utility System</div>
    <div style='margin-top:12px;'>
        <span class='live-indicator' style='justify-content:center;'>
            <div class='live-dot'></div>
            MISINFORMATION DETECTION ACTIVE
        </span>
    </div>
</div>
<div class='nexus-divider'></div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

if page == "⚡ DETECTOR":

    # Quick stats bar
    col1, col2, col3, col4, col5 = st.columns(5)
    for col, label, val in [
        (col1, "ACCURACY",  f"{metrics['accuracy']*100:.1f}%"),
        (col2, "PRECISION", f"{metrics['precision']*100:.1f}%"),
        (col3, "RECALL",    f"{metrics['recall']*100:.1f}%"),
        (col4, "F1 SCORE",  f"{metrics['f1_score']*100:.1f}%"),
        (col5, "ROC-AUC",   f"{metrics['roc_auc']*100:.1f}%"),
    ]:
        col.markdown(f"""
        <div class='stat-panel'>
            <div class='stat-value'>{val}</div>
            <div class='stat-label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='nexus-divider'></div>", unsafe_allow_html=True)

    # Sample loader
    st.markdown("<div class='section-header'>SAMPLE INPUTS</div>", unsafe_allow_html=True)
    with st.expander("◈ LOAD PRELOADED TEST SIGNAL"):
        c1, c2 = st.columns(2)
        sample_real = (
            "Scientists at Harvard University published research in Nature confirming "
            "that regular physical exercise reduces cardiovascular disease risk by 30%. "
            "The study followed 50,000 participants over 10 years."
        )
        sample_fake = (
            "BREAKING: Top government insider EXPOSES the deep state's secret plan to "
            "implant microchips via vaccines! Big Pharma is HIDING the truth — share "
            "before this gets DELETED forever!!!"
        )
        if c1.button("📡 LOAD  ·  AUTHENTIC SIGNAL", use_container_width=True):
            st.session_state["input_text"] = sample_real
        if c2.button("⚠️ LOAD  ·  ANOMALOUS SIGNAL", use_container_width=True):
            st.session_state["input_text"] = sample_fake

    # Input terminal
    st.markdown("<div class='section-header'>INPUT TERMINAL</div>", unsafe_allow_html=True)
    st.markdown("<div class='terminal-label'>PASTE NEWS ARTICLE OR HEADLINE</div>", unsafe_allow_html=True)

    input_text = st.text_area(
        label="input",
        value=st.session_state.get("input_text", ""),
        height=180,
        placeholder="_ AWAITING DATA INPUT...",
        label_visibility="collapsed",
    )

    word_count = len(input_text.split()) if input_text.strip() else 0
    char_count = len(input_text)

    col_a, col_b, col_c, col_d = st.columns([3, 1, 1, 1])
    analyse_btn = col_a.button("⚡ INITIATE ANALYSIS SEQUENCE", type="primary", use_container_width=True)
    clear_btn   = col_b.button("✕ PURGE", use_container_width=True)

    col_c.markdown(f"""
    <div style='text-align:center; padding:8px 0;'>
        <div style='font-family:Share Tech Mono,monospace; font-size:0.6rem;
                    color:rgba(0,255,200,0.4); text-transform:uppercase; letter-spacing:0.15em;'>
            WORDS
        </div>
        <div style='font-family:Orbitron,monospace; font-size:1rem;
                    color:#00ffc8; font-weight:700;'>
            {word_count}
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_d.markdown(f"""
    <div style='text-align:center; padding:8px 0;'>
        <div style='font-family:Share Tech Mono,monospace; font-size:0.6rem;
                    color:rgba(0,255,200,0.4); text-transform:uppercase; letter-spacing:0.15em;'>
            CHARS
        </div>
        <div style='font-family:Orbitron,monospace; font-size:1rem;
                    color:#00ffc8; font-weight:700;'>
            {char_count}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if clear_btn:
        st.session_state["input_text"] = ""
        st.rerun()

    if analyse_btn:
        if not input_text.strip():
            st.markdown("""
            <div style='background:rgba(255,170,0,0.06); border:1px solid rgba(255,170,0,0.3);
                        border-radius:4px; padding:16px; margin:12px 0;
                        font-family:Share Tech Mono,monospace; font-size:0.8rem;
                        color:rgba(255,170,0,0.8); letter-spacing:0.1em;'>
                ⚠ WARNING: NO INPUT SIGNAL DETECTED. PLEASE SUPPLY DATA TO ANALYSE.
            </div>
            """, unsafe_allow_html=True)
        else:
            with st.spinner("⚡ Neural cores processing..."):
                result = predict(input_text, vectorizer, clf)

            label      = result["label"]
            confidence = result["confidence"]
            fake_prob  = result["fake_prob"]
            real_prob  = result["real_prob"]

            st.markdown("<div class='nexus-divider'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>ANALYSIS RESULT</div>", unsafe_allow_html=True)

            left, right = st.columns([1.2, 1])

            with left:
                if label == "FAKE":
                    st.markdown(f"""
                    <div class='verdict-card verdict-fake'>
                        <div class='verdict-label'>◈ NEXUS VERDICT</div>
                        <div class='verdict-text'>⚠ FAKE NEWS</div>
                        <div class='verdict-confidence'>
                            CONFIDENCE LEVEL: {confidence*100:.2f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='verdict-card verdict-real'>
                        <div class='verdict-label'>◈ NEXUS VERDICT</div>
                        <div class='verdict-text'>✓ AUTHENTIC</div>
                        <div class='verdict-confidence'>
                            CONFIDENCE LEVEL: {confidence*100:.2f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            with right:
                st.markdown("<div class='section-header'>PROBABILITY MATRIX</div>", unsafe_allow_html=True)
                st.markdown(f"""
                <div style='margin-top:12px;'>
                    <div class='prob-row'>
                        <span class='prob-label-real'>◆ AUTHENTIC</span>
                        <span class='prob-label-real' style='font-family:Share Tech Mono,monospace;
                              font-size:0.7rem;'>{real_prob*100:.2f}%</span>
                    </div>
                    <div class='prob-track'>
                        <div class='prob-bar-real' style='width:{real_prob*100}%;'></div>
                    </div>

                    <div class='prob-row' style='margin-top:16px;'>
                        <span class='prob-label-fake'>◆ MISINFORMATION</span>
                        <span class='prob-label-fake' style='font-family:Share Tech Mono,monospace;
                              font-size:0.7rem;'>{fake_prob*100:.2f}%</span>
                    </div>
                    <div class='prob-track'>
                        <div class='prob-bar-fake' style='width:{fake_prob*100}%;'></div>
                    </div>

                    <div style='margin-top:24px; padding:14px;
                                background:rgba(0,255,200,0.03);
                                border:1px solid rgba(0,255,200,0.08);
                                border-radius:4px;'>
                        <div style='font-family:Share Tech Mono,monospace; font-size:0.65rem;
                                    color:rgba(0,255,200,0.4); letter-spacing:0.15em;
                                    text-transform:uppercase; margin-bottom:6px;'>
                            SIGNAL CLASSIFICATION
                        </div>
                        <div style='font-family:Rajdhani,sans-serif; font-size:0.85rem;
                                    color:rgba(200,220,240,0.7); line-height:1.6;'>
                            {'This article exhibits linguistic patterns consistent with <span style="color:#ff3c50;">misinformation</span> — sensationalist language, emotional manipulation, and unverified claims detected.' 
                            if label == 'FAKE' else 
                            'This article exhibits linguistic patterns consistent with <span style="color:#00ff64;">authentic journalism</span> — credible sourcing, factual tone, and institutional attribution detected.'}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📡 ANALYTICS":

    st.markdown("<div class='section-header'>PERFORMANCE METRICS</div>", unsafe_allow_html=True)

    cols = st.columns(5)
    for col, label, val in [
        (cols[0], "ACCURACY",  metrics['accuracy']),
        (cols[1], "PRECISION", metrics['precision']),
        (cols[2], "RECALL",    metrics['recall']),
        (cols[3], "F1 SCORE",  metrics['f1_score']),
        (cols[4], "ROC-AUC",   metrics['roc_auc']),
    ]:
        col.metric(label, f"{val*100:.2f}%")

    st.markdown("<div class='nexus-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>EVALUATION CHARTS</div>", unsafe_allow_html=True)

    chart_files = [
        ("01_label_distribution.png", "DATASET DISTRIBUTION"),
        ("02_article_length.png",     "ARTICLE LENGTH ANALYSIS"),
        ("03_confusion_matrix.png",   "CONFUSION MATRIX"),
        ("04_roc_curve.png",          "ROC CURVE"),
        ("05_metrics_summary.png",    "METRICS OVERVIEW"),
        ("06_top_features.png",       "TOP TF-IDF FEATURES"),
        ("07_cross_validation.png",   "CROSS-VALIDATION RESULTS"),
    ]

    pairs = list(chart_files)
    for i in range(0, len(pairs), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j < len(pairs):
                fname, title = pairs[i + j]
                fpath = os.path.join(CHARTS_DIR, fname)
                with cols[j]:
                    st.markdown(f"<div class='chart-card'><div class='chart-title'>{title}</div>", unsafe_allow_html=True)
                    if os.path.exists(fpath):
                        st.image(fpath, use_column_width=True)
                    else:
                        st.markdown("""
                        <div style='text-align:center; padding:40px;
                                    font-family:Share Tech Mono,monospace; font-size:0.7rem;
                                    color:rgba(0,255,200,0.3); letter-spacing:0.2em;'>
                            [ CHART NOT FOUND — RUN TRAIN.PY FIRST ]
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — SYSTEM INFO
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔬 SYSTEM INFO":

    st.markdown("<div class='section-header'>SYSTEM OVERVIEW</div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='background:rgba(0,255,200,0.03); border:1px solid rgba(0,255,200,0.12);
                border-radius:4px; padding:24px; margin-bottom:20px;'>
        <div style='font-family:Orbitron,monospace; font-size:1rem; font-weight:700;
                    color:#00ffc8; letter-spacing:0.2em; margin-bottom:16px;'>
            NEXUS · MISINFORMATION DETECTION ENGINE
        </div>
        <div class='info-row'>
            <div class='info-item'>
                <div class='info-key'>STUDENT</div>
                <div class='info-val'>Bhavishya Dubey</div>
            </div>
            <div class='info-item'>
                <div class='info-key'>ROLL NO</div>
                <div class='info-val'>11</div>
            </div>
            <div class='info-item'>
                <div class='info-key'>GUIDE</div>
                <div class='info-val'>Prof. Priyanka Brid</div>
            </div>
            <div class='info-item'>
                <div class='info-key'>ALGORITHM</div>
                <div class='info-val'>TF-IDF + Logistic Regression</div>
            </div>
            <div class='info-item'>
                <div class='info-key'>CLASSIFICATION</div>
                <div class='info-val'>Binary (REAL / FAKE)</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>PROCESSING PIPELINE</div>", unsafe_allow_html=True)

    steps = [
        ("01", "TEXT INGESTION", "Raw news article or headline is received as input"),
        ("02", "PREPROCESSING", "Lowercasing · URL/HTML removal · Punctuation strip · Number normalisation · Stopword removal"),
        ("03", "TF-IDF VECTORISATION", "Text converted to numerical feature matrix (10,000 features, bigrams, log TF scaling)"),
        ("04", "LOGISTIC REGRESSION", "Binary classifier computes class probabilities via sigmoid function"),
        ("05", "VERDICT OUTPUT", "REAL / FAKE label + confidence score returned to interface"),
    ]

    for code, title, desc in steps:
        st.markdown(f"""
        <div style='display:flex; gap:20px; align-items:flex-start;
                    background:rgba(0,255,200,0.02); border:1px solid rgba(0,255,200,0.08);
                    border-radius:4px; padding:16px; margin-bottom:10px;'>
            <div style='font-family:Orbitron,monospace; font-size:1.2rem; font-weight:900;
                        color:rgba(0,255,200,0.2); flex-shrink:0; width:36px; text-align:center;'>
                {code}
            </div>
            <div>
                <div style='font-family:Orbitron,monospace; font-size:0.65rem; font-weight:700;
                            color:#00ffc8; letter-spacing:0.2em; margin-bottom:4px;'>
                    {title}
                </div>
                <div style='font-family:Rajdhani,sans-serif; font-size:0.9rem;
                            color:rgba(200,220,240,0.65); line-height:1.5;'>
                    {desc}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>TECHNICAL SPECIFICATIONS</div>", unsafe_allow_html=True)

    spec_cols = st.columns(2)
    with spec_cols[0]:
        st.markdown("""
        <div style='background:rgba(0,255,200,0.02); border:1px solid rgba(0,255,200,0.10);
                    border-radius:4px; padding:20px;'>
            <div style='font-family:Orbitron,monospace; font-size:0.65rem; color:rgba(0,255,200,0.5);
                        letter-spacing:0.25em; text-transform:uppercase; margin-bottom:14px;'>
                VECTORISER CONFIG
            </div>
            <table style='border:none;'>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>max_features</td><td style='border:none; color:#c8d8e8;'>10,000</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>ngram_range</td><td style='border:none; color:#c8d8e8;'>(1, 2)</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>sublinear_tf</td><td style='border:none; color:#c8d8e8;'>True</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>min_df</td><td style='border:none; color:#c8d8e8;'>2</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>max_df</td><td style='border:none; color:#c8d8e8;'>0.95</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with spec_cols[1]:
        st.markdown("""
        <div style='background:rgba(0,255,200,0.02); border:1px solid rgba(0,255,200,0.10);
                    border-radius:4px; padding:20px;'>
            <div style='font-family:Orbitron,monospace; font-size:0.65rem; color:rgba(0,255,200,0.5);
                        letter-spacing:0.25em; text-transform:uppercase; margin-bottom:14px;'>
                CLASSIFIER CONFIG
            </div>
            <table style='border:none;'>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>algorithm</td><td style='border:none; color:#c8d8e8;'>Logistic Regression</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>C (regularisation)</td><td style='border:none; color:#c8d8e8;'>1.0 (L2)</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>solver</td><td style='border:none; color:#c8d8e8;'>lbfgs</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>max_iter</td><td style='border:none; color:#c8d8e8;'>1000</td></tr>
                <tr><td style='border:none; color:rgba(0,255,200,0.4); font-family:Share Tech Mono,monospace; font-size:0.72rem;'>random_state</td><td style='border:none; color:#c8d8e8;'>42</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='margin-top:24px; padding:16px 20px;
                background:rgba(0,168,255,0.04); border:1px solid rgba(0,168,255,0.15);
                border-radius:4px; font-family:Share Tech Mono,monospace;
                font-size:0.7rem; color:rgba(0,168,255,0.6); letter-spacing:0.1em;
                line-height:1.8;'>
        ◈ NEXUS uses TF-IDF to transform raw text into a sparse numerical matrix where each
        dimension represents the relative importance of a word or bigram to that specific
        document. Logistic Regression then maps this high-dimensional feature space to a
        binary probability distribution [P(REAL), P(FAKE)] via the sigmoid function.
        The model is evaluated on an 80/20 train-test split with stratified sampling
        and validated via 5-fold cross-validation.
    </div>
    """, unsafe_allow_html=True)
