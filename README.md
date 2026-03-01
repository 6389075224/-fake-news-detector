# 🔍 Fake News & Misinformation Detector

**Student:** Bhavishya Dubey | **Roll No:** 11 | **Guide:** Prof. Priyanka Brid

A complete Machine Learning system to automatically classify news articles as **REAL** or **FAKE** using TF-IDF feature extraction and Logistic Regression.

---

## 📁 Project Structure

```
fake_news_detector/
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator
│   └── news_dataset.csv        # Generated after first run
├── models/
│   ├── tfidf_vectorizer.pkl    # Saved TF-IDF vectorizer
│   ├── logistic_regression.pkl # Saved trained model
│   └── metrics.json            # Evaluation metrics
├── charts/
│   ├── 01_label_distribution.png
│   ├── 02_article_length.png
│   ├── 03_confusion_matrix.png
│   ├── 04_roc_curve.png
│   ├── 05_metrics_summary.png
│   ├── 06_top_features.png
│   └── 07_cross_validation.png
├── utils/
│   └── preprocessor.py         # Text cleaning pipeline
├── train.py                    # Full training pipeline
├── predict.py                  # CLI prediction tool
├── app.py                      # Streamlit web application
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
```
This will:
- Generate the dataset (if not present)
- Preprocess text
- Fit TF-IDF vectorizer
- Train Logistic Regression
- Save model to `models/`
- Save 7 evaluation charts to `charts/`

### 3. Launch the web app
```bash
streamlit run app.py
```

### 4. Predict from command line
```bash
# Single article
python predict.py "Scientists confirmed that exercise reduces heart disease risk."

# Interactive mode
python predict.py
```

---

## 🧠 Methodology

### Text Preprocessing Pipeline
1. Lowercasing
2. URL and HTML tag removal
3. Punctuation stripping
4. Number normalisation (`<NUM>` token)
5. Stopword removal

### TF-IDF Vectorisation
- `max_features = 10,000`
- `ngram_range = (1, 2)` — unigrams and bigrams
- `sublinear_tf = True` — log-scaled TF
- `min_df = 2`, `max_df = 0.95`

### Logistic Regression
- `C = 1.0` (L2 regularisation)
- `solver = lbfgs`
- `max_iter = 1000`

---

## 📊 Evaluation Charts Generated

| # | Chart | Description |
|---|-------|-------------|
| 1 | Label Distribution | Real vs Fake article counts |
| 2 | Article Length | Word count histogram per class |
| 3 | Confusion Matrix | TP/TN/FP/FN breakdown |
| 4 | ROC Curve | AUC performance |
| 5 | Metrics Summary | Accuracy, Precision, Recall, F1, AUC |
| 6 | Top TF-IDF Features | Most predictive words per class |
| 7 | Cross-Validation | 5-fold CV accuracy scores |

---

## 📚 Tools & Technologies

| Tool | Purpose |
|------|---------|
| Python | Programming language |
| scikit-learn | TF-IDF, Logistic Regression, metrics |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Chart generation |
| Streamlit | Interactive web application |
| Joblib | Model serialisation |
