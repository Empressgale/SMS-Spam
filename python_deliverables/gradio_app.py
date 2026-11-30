"""
Gradio Interactive Demo Application
A Comparative Analysis of Feature Extraction Techniques for SMS Spam Classification

Run with:
    python gradio_app.py
"""

import time
import numpy as np
import gradio as gr
from sms_spam_comparative_analysis import (
    ensure_nltk_resources,
    load_sms_dataset,
    preprocess_sms,
    run_comparative_benchmark,
)

ensure_nltk_resources()
dataset_df = load_sms_dataset("sms_spam_collection.csv")
summary_df, best_pipeline = run_comparative_benchmark(dataset_df, random_state=42)


def classify_sms(message: str):
    if not message or not message.strip():
        return "Please enter an SMS message.", {}, ""

    t0 = time.perf_counter()
    cleaned = preprocess_sms(message)
    vec = best_pipeline["vectorizer"].transform([cleaned])
    clf = best_pipeline["classifier"]
    pred = clf.predict(vec)[0]
    latency_us = (time.perf_counter() - t0) * 1_000_000.0

    label = "Spam" if pred == 1 else "Ham"

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(vec)[0]
        confidences = {"Ham": float(probs[0]), "Spam": float(probs[1])}
    elif hasattr(clf, "decision_function"):
        margin = float(clf.decision_function(vec)[0])
        spam_prob = float(1.0 / (1.0 + np.exp(-margin)))
        confidences = {"Ham": 1.0 - spam_prob, "Spam": spam_prob}
    else:
        confidences = {label: 1.0}

    trace = (
        f"Active Best Pipeline: {best_pipeline['feature_name']} + {best_pipeline['classifier_name']}\n"
        f"Inference Latency: {latency_us:.1f} us\n"
        f"Preprocessed Output: {cleaned}"
    )
    return label, confidences, trace


demo = gr.Interface(
    fn=classify_sms,
    inputs=gr.Textbox(
        lines=4,
        label="Input SMS Text Message",
        placeholder="Type or paste an SMS message here...",
    ),
    outputs=[
        gr.Textbox(label="Predicted Class (Ham / Spam)"),
        gr.Label(label="Class Confidence"),
        gr.Textbox(lines=4, label="Preprocessing & Runtime Trace"),
    ],
    title="SMS Spam Classifier (Best Benchmarked Pipeline)",
    description=(
        f"Model: {best_pipeline['feature_name']} + {best_pipeline['classifier_name']} "
        f"(Accuracy: {best_pipeline['accuracy']:.4f}, F1-Score: {best_pipeline['f1']:.4f})"
    ),
    examples=[
        ["Hey are we still meeting at the library around 3pm for algorithms review?"],
        ["CONGRATULATIONS! You have WON a £1,000 cash prize! Call 09061701461 now to claim."],
        ["URGENT ACCOUNT ALERT: Your bank account has been suspended. Verify at http://secure-bank-verify.co"],
        ["Your dentist appointment is confirmed for Tuesday at 10:30 AM."],
    ],
)

if __name__ == "__main__":
    demo.launch()
