"""
================================================================================
Lagos State University (LASU) - Department of Computer Science
300-Level Computer Science Mock Project
Title: A Comparative Analysis of Feature Extraction Techniques for SMS Spam
       Classification Using Machine Learning
Group Members: Oseni Roqeeb Olamipo, Raheem Mubarak Ademola,
               Raheem Olarewaju Richard, Chukwujekwu Chinemerem,
               Owolabi Esther Oluwabusayo
================================================================================

This standalone script implements the complete experimental pipeline:
  1. Loads the UCI SMS Spam Collection dataset (or generates a clean fallback
     DataFrame with identical 'v1' [ham/spam] and 'v2' [message] columns).
  2. Performs NLP text preprocessing (lowercasing, punctuation/digit removal,
     tokenization, English stop-word removal, and WordNet lemmatization).
  3. Splits data into 80% stratified training and 20% testing subsets.
  4. Benchmarks three feature extraction techniques:
       - Bag-of-Words (CountVectorizer)
       - TF-IDF (TfidfVectorizer)
       - N-grams: Unigrams + Bigrams (TfidfVectorizer(ngram_range=(1, 2)))
  5. Evaluates three classifiers across each feature extractor (9 pipelines):
       - Multinomial Naive Bayes (MultinomialNB)
       - Support Vector Machine (LinearSVC)
       - Logistic Regression (LogisticRegression)
  6. Measures Accuracy, Precision, Recall, F1-Score, Training Time (ms),
     and Inference Latency (ms total & microseconds/message).
  7. Exports a summary CSV, Matplotlib comparison plots, and the best model.
"""

import os
import re
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ------------------------------------------------------------------------------
# 1. Ensure Required NLTK Resources Are Available
# ------------------------------------------------------------------------------
def ensure_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


# ------------------------------------------------------------------------------
# 2. Dataset Loader (UCI SMS Spam Collection or Clean Built-in Corpus)
# ------------------------------------------------------------------------------
def load_sms_dataset(csv_path: str = "sms_spam_collection.csv") -> pd.DataFrame:
    """
    Loads an SMS dataset with 'v1' (ham/spam) and 'v2' (message) columns.
    Supports standard UCI spam.csv (latin-1) or exports a clean sample corpus
    if no external file is present so the script runs immediately out-of-the-box.
    """
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, encoding="latin-1")
        if {"v1", "v2"}.issubset(df.columns):
            df = df[["v1", "v2"]].dropna()
            df["v1"] = df["v1"].str.strip().str.lower()
            return df
        if {"label", "message"}.issubset(df.columns):
            df = df[["label", "message"]].rename(
                columns={"label": "v1", "message": "v2"}
            ).dropna()
            df["v1"] = df["v1"].str.strip().str.lower()
            return df

    # Clean fallback sample DataFrame mimicking UCI SMS Spam Collection structure
    sample_rows = [
        ("ham", "Hey are we still meeting at the library around 3pm for algorithms review?"),
        ("ham", "Just got on the bus, should be home in about twenty minutes."),
        ("ham", "Prof. Okonkwo moved tomorrow morning lecture to Room 204."),
        ("ham", "Can you send me the PDF slides from yesterday seminar when free?"),
        ("ham", "Running five minutes late, stuck behind traffic near the bridge."),
        ("ham", "Did you finish the database normalization assignment yet?"),
        ("ham", "Mom asked if you are coming over for dinner this Sunday evening."),
        ("ham", "Okay sounds good, I will call you once I wrap up this lab report."),
        ("ham", "Your dentist appointment is confirmed for Tuesday at 10:30 AM."),
        ("ham", "Thanks for helping me debug that Python script earlier tonight!"),
        ("ham", "Your verification code for campus portal login is 482910."),
        ("ham", "FedEx delivery update: your package will arrive today between 2pm and 5pm."),
        ("ham", "I will bring my laptop so we can test the scikit-learn notebook together."),
        ("ham", "Let us grab coffee before the guest speaker arrives at noon."),
        ("ham", "Remember to save your Jupyter notebook checkpoints before closing."),
        ("ham", "Could you check if the dataset CSV file has UTF-8 encoding?"),
        ("spam", "CONGRATULATIONS! You have WON a £1,000 cash prize! Call 09061701461 now to claim."),
        ("spam", "URGENT! Your mobile number has been selected for a FREE iPhone 16 Pro. Click http://claim-prize.biz"),
        ("spam", "FREE entry in 2 a weekly competition to win FA Cup tickets! Text FA to 87121. T&Cs apply 18+."),
        ("spam", "URGENT ACCOUNT ALERT: Your bank account has been suspended. Verify at http://secure-bank-verify.co"),
        ("spam", "You are awarded a guaranteed £500 bonus voucher! Reply CLAIM to 80082 within 24 hours."),
        ("spam", "SIX chances to win CASH! From 100 to 20,000 pounds txt CSH11 to 87575. Cost 150p/day."),
        ("spam", "URGENT! Your PayPal account has been limited. Confirm billing details at http://pp-verify-id.net"),
        ("spam", "Get approved for a $5,000 instant personal loan today regardless of credit history!"),
        ("spam", "Delivery Notice: Parcel held due to unpaid customs fee of $2.99. Pay at http://track-parcel-fee.com"),
        ("spam", "FREE RINGTONE! Text GET to 88222 to download chart hits! £1.50 per week until you text STOP."),
        ("spam", "Claim your complimentary $250 Amazon Gift Card! Tap link to claim: http://amzn-reward-gift.xyz"),
        ("spam", "WIN £5,000 CASH THIS FRIDAY! Reply CASH to 80876 for automatic jackpot entry! £1.50/msg."),
    ]
    # Replicate with slight variations if external CSV is not provided
    df = pd.DataFrame(sample_rows * 6, columns=["v1", "v2"])
    return df


# ------------------------------------------------------------------------------
# 3. Text Preprocessing Pipeline
# ------------------------------------------------------------------------------
STOP_WORDS = set(stopwords.words("english")) if nltk else set()
LEMMATIZER = WordNetLemmatizer()


def preprocess_sms(text: str) -> str:
    """
    Applies standardized NLP preprocessing to a raw SMS string:
      1. Lowercase conversion
      2. Punctuation and numeric digit removal
      3. Word tokenization
      4. English stop-word removal
      5. WordNet lemmatization
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    cleaned_tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if len(tok) > 1 and tok not in STOP_WORDS
    ]
    return " ".join(cleaned_tokens)


# ------------------------------------------------------------------------------
# 4. Comparative Benchmark Experiment (3 Feature Extractors x 3 Classifiers)
# ------------------------------------------------------------------------------
def run_comparative_benchmark(df: pd.DataFrame, random_state: int = 42):
    print(f"[INFO] Loaded dataset with {len(df)} messages.")
    print(df["v1"].value_counts().to_string())

    df = df.copy()
    df["cleaned_text"] = df["v2"].apply(preprocess_sms)
    df["target"] = df["v1"].map({"ham": 0, "spam": 1})

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["cleaned_text"],
        df["target"],
        test_size=0.20,
        random_state=random_state,
        stratify=df["target"],
    )
    print(f"\n[INFO] 80/20 Stratified Split -> Train: {len(X_train_raw)} | Test: {len(X_test_raw)}")

    feature_extractors = {
        "Bag-of-Words (CountVectorizer)": CountVectorizer(),
        "TF-IDF (TfidfVectorizer)": TfidfVectorizer(),
        "N-grams (Unigrams + Bigrams)": TfidfVectorizer(ngram_range=(1, 2)),
    }

    classifiers = {
        "Multinomial Naive Bayes": lambda: MultinomialNB(alpha=1.0),
        "Support Vector Machine (LinearSVC)": lambda: LinearSVC(random_state=random_state),
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=random_state),
    }

    records = []
    best_score = -1.0
    best_artifacts = None

    for feat_name, vectorizer in feature_extractors.items():
        for clf_name, clf_factory in classifiers.items():
            clf = clf_factory()

            # Measure training time (vectorization fit_transform + classifier fit)
            t0 = time.perf_counter()
            X_train_vec = vectorizer.fit_transform(X_train_raw)
            clf.fit(X_train_vec, y_train)
            train_time_ms = (time.perf_counter() - t0) * 1000.0

            # Measure inference latency on full 20% test split
            t1 = time.perf_counter()
            X_test_vec = vectorizer.transform(X_test_raw)
            y_pred = clf.predict(X_test_vec)
            infer_total_ms = (time.perf_counter() - t1) * 1000.0
            infer_per_msg_us = (infer_total_ms * 1000.0) / len(X_test_raw)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            cm = confusion_matrix(y_test, y_pred)

            records.append(
                {
                    "Feature Extraction": feat_name,
                    "Classifier": clf_name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "Vocab Size": len(vectorizer.vocabulary_),
                    "Train Time (ms)": round(train_time_ms, 3),
                    "Inference Total (ms)": round(infer_total_ms, 3),
                    "Latency (us/msg)": round(infer_per_msg_us, 2),
                }
            )

            # Track best-performing pipeline by F1-Score
            if f1 > best_score:
                best_score = f1
                best_artifacts = {
                    "feature_name": feat_name,
                    "classifier_name": clf_name,
                    "vectorizer": vectorizer,
                    "classifier": clf,
                    "confusion_matrix": cm,
                    "f1": f1,
                    "accuracy": acc,
                }

    results_df = pd.DataFrame(records).sort_values(
        by=["F1-Score", "Accuracy", "Latency (us/msg)"],
        ascending=[False, False, True],
    )
    return results_df, best_artifacts


# ------------------------------------------------------------------------------
# 5. Visualization Generator (Matplotlib)
# ------------------------------------------------------------------------------
def plot_benchmark_results(results_df: pd.DataFrame, output_path: str = "benchmark_comparison.png") -> None:
    labels = [
        f"{row['Feature Extraction'].split(' ')[0]}\n+ {row['Classifier'].split(' ')[0]}"
        for _, row in results_df.iterrows()
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Plot 1: Accuracy vs F1-Score
    x = np.arange(len(labels))
    width = 0.35
    axes[0].bar(x - width / 2, results_df["Accuracy"], width, label="Accuracy", color="#1D4ED8")
    axes[0].bar(x + width / 2, results_df["F1-Score"], width, label="F1-Score", color="#0F766E")
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Classification Performance Across Pipelines")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Plot 2: Training Time vs Inference Latency
    axes[1].bar(x - width / 2, results_df["Train Time (ms)"], width, label="Train Time (ms)", color="#D97706")
    axes[1].bar(x + width / 2, results_df["Inference Total (ms)"], width, label="Inference Total (ms)", color="#475569")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Time (milliseconds)")
    axes[1].set_title("Computational Runtime Comparison")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"[INFO] Saved comparison visualization to {output_path}")


# ------------------------------------------------------------------------------
# 6. Entry Point
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    ensure_nltk_resources()
    # Re-initialize stopwords after ensuring NLTK download
    STOP_WORDS = set(stopwords.words("english"))

    dataset = load_sms_dataset("sms_spam_collection.csv")
    summary_df, best = run_comparative_benchmark(dataset, random_state=42)

    print("\n================ COMPARATIVE BENCHMARK SUMMARY ================")
    print(summary_df.to_string(index=False))

    print(
        f"\n[BEST PIPELINE] {best['feature_name']} + {best['classifier_name']} "
        f"| Accuracy={best['accuracy']:.4f}, F1-Score={best['f1']:.4f}"
    )

    summary_df.to_csv("benchmark_summary.csv", index=False)
    joblib.dump(
        {"vectorizer": best["vectorizer"], "classifier": best["classifier"]},
        "best_sms_spam_model.joblib",
    )
    plot_benchmark_results(summary_df)

    # Interactive CLI test
    print("\nType an SMS message to classify in real time (or 'quit' to exit):")
    while True:
        try:
            sample = input("SMS > ").strip()
        except EOFError:
            break
        if not sample or sample.lower() in {"quit", "exit"}:
            break
        cleaned = preprocess_sms(sample)
        vec = best["vectorizer"].transform([cleaned])
        pred = best["classifier"].predict(vec)[0]
        label = "SPAM" if pred == 1 else "HAM"
        print(f"Prediction: {label} | Preprocessed: '{cleaned}'")
