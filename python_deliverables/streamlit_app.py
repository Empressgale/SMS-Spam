"""
Lagos State University (LASU) — Department of Computer Science
Interactive Web Application with Strict Public / Admin Separation (RBAC)
Project: A Comparative Analysis of Feature Extraction Techniques for SMS Spam Classification

Architecture & Security Boundaries:
  1. Global Academic Layout:
     - Deep slate blue (#0F294A) and crisp white academic styling.
     - Header featuring LASU Computer Science project title and a subtle
       "Admin Portal" trigger in the top-right / sidebar footer.

  2. Public User Interface (Default View — "SMS Spam Detector"):
     - Accessible to all visitors with zero exposure of admin controls.
     - Custom SMS input box with instant "Ham" vs "Spam" output and confidence meters.
     - Interactive comparative toggles for Feature Extractors (BoW, TF-IDF, N-grams)
       and Classifiers (Naive Bayes, SVM, Logistic Regression) showing real-time
       benchmark metrics and prediction shifts.
     - Nigerian Bank, USSD, and MNO Whitelist Guardrail toggle.

  3. Secure Admin Authentication & Hidden Portal:
     - Strictly authenticates Email ("princessolaxy@gmail.com") and Password
       ("240591289") via constant-time SHA-256 comparison (hmac.compare_digest).
     - When unauthenticated, all admin components remain completely absent from
       the Streamlit DOM/view.

  4. Admin-Only Block ("Model Training & False Positive Management"):
     - Review log of misclassified service alerts (bank OTPs, delivery updates, alerts).
     - Secure re-labeling form ("ham" / "spam") and protected write to `feedback_dataset.csv`.
     - Secure "Logout" button reverting the session cleanly to public view.

Run with:
    streamlit run streamlit_app.py
"""

import hashlib
import hmac
import os
import re
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from nigerian_sms_whitelist import is_trusted_transaction
from sms_spam_comparative_analysis import (
    ensure_nltk_resources,
    load_sms_dataset,
    preprocess_sms,
    run_comparative_benchmark,
)

# ------------------------------------------------------------------------------
# Configuration & Constants
# ------------------------------------------------------------------------------
BASE_DATASET_PATH = "sms_spam_collection.csv"
CLASSIFICATION_LOG_PATH = "classification_logs.csv"
FEEDBACK_LOG_PATH = "feedback_dataset.csv"
BEST_MODEL_PATH = "best_sms_spam_model.joblib"

FEATURE_OPTIONS = [
    "Bag-of-Words (CountVectorizer)",
    "TF-IDF (TfidfVectorizer)",
    "N-grams (Unigrams + Bigrams)",
]

CLASSIFIER_OPTIONS = [
    "Multinomial Naive Bayes",
    "Support Vector Machine (LinearSVC)",
    "Logistic Regression",
]

SERVICE_ALERT_PATTERN = re.compile(
    r"\b(?:otp|token|pin|alert|acct|account|nuban|balance|bal|gtbank|access|"
    r"zenith|first\s*bank|uba|opay|palmpay|kuda|moniepoint|mtn|airtel|glo|"
    r"9mobile|delivery|parcel|shipment|courier)\b",
    re.IGNORECASE,
)

# Admin credentials (configurable via environment variables, defaulting to authorized LASU researcher)
_raw_admin_email = os.getenv("THESIS_ADMIN_EMAIL", "").strip().lower()
EXPECTED_ADMIN_EMAIL = _raw_admin_email if _raw_admin_email else "princessolaxy@gmail.com"
EXPECTED_EMAIL_HASH = hashlib.sha256(EXPECTED_ADMIN_EMAIL.encode("utf-8")).hexdigest()

_raw_admin_pwd = os.getenv("THESIS_ADMIN_PASSWORD", "").strip()
EXPECTED_ADMIN_PASSWORD = _raw_admin_pwd if _raw_admin_pwd else "240591289"
EXPECTED_PASSWORD_HASH = hashlib.sha256(EXPECTED_ADMIN_PASSWORD.encode("utf-8")).hexdigest()

st.set_page_config(
    page_title="LASU SMS Spam Classification Lab",
    layout="wide",
)

# Academic Deep Slate Blue & Crisp White Theme Polish
st.markdown(
    """
    <style>
      .stApp {
        background-color: #f8fafc;
        color: #0f172a;
      }
      .lasu-banner {
        background-color: #0f294a;
        color: #ffffff;
        padding: 1.5rem 1.75rem;
        border-radius: 8px;
        margin-bottom: 1.25rem;
      }
      .lasu-kicker {
        font-size: 0.78rem;
        color: #cbd5e1;
        letter-spacing: 0.01em;
        margin-bottom: 0.4rem;
      }
      .lasu-title {
        font-size: 1.5rem;
        font-weight: 700;
        line-height: 1.25;
        margin: 0;
        color: #ffffff;
      }
      .lasu-subtitle {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin-top: 0.5rem;
        margin-bottom: 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

ensure_nltk_resources()


# ------------------------------------------------------------------------------
# RBAC Authentication & Audit Logging Helpers
# ------------------------------------------------------------------------------
def verify_admin_credentials(candidate_email: str, candidate_password: str) -> bool:
    """Performs constant-time SHA-256 verification of both administrator email and password."""
    if not candidate_email or not candidate_password:
        return False
    norm_email = candidate_email.strip().lower()
    email_hash = hashlib.sha256(norm_email.encode("utf-8")).hexdigest()
    pwd_hash = hashlib.sha256(candidate_password.encode("utf-8")).hexdigest()
    return hmac.compare_digest(email_hash, EXPECTED_EMAIL_HASH) and hmac.compare_digest(
        pwd_hash, EXPECTED_PASSWORD_HASH
    )


def is_admin_authenticated() -> bool:
    """Enforces strict RBAC role check before rendering or executing admin actions."""
    return st.session_state.get("user_role") == "admin"


def load_classification_logs() -> pd.DataFrame:
    """Loads recent public inference audit logs (read-only for dataset isolation)."""
    columns = [
        "timestamp",
        "message",
        "predicted_label",
        "confidence",
        "feature_extractor",
        "classifier",
    ]
    if os.path.exists(CLASSIFICATION_LOG_PATH):
        df = pd.read_csv(CLASSIFICATION_LOG_PATH)
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns]
    return pd.DataFrame(columns=columns)


def append_classification_log(
    message: str,
    predicted_label: str,
    confidence: float,
    feature_extractor: str,
    classifier: str,
) -> None:
    """Records a public inference event without touching the training dataset."""
    logs_df = load_classification_logs()
    new_entry = pd.DataFrame(
        [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "message": message.strip(),
                "predicted_label": predicted_label,
                "confidence": round(confidence, 4),
                "feature_extractor": feature_extractor,
                "classifier": classifier,
            }
        ]
    )
    updated = pd.concat([logs_df, new_entry], ignore_index=True).tail(500)
    updated.to_csv(CLASSIFICATION_LOG_PATH, index=False)


def load_feedback_log() -> pd.DataFrame:
    """Loads verified admin corrections from `feedback_dataset.csv`."""
    columns = ["timestamp", "v1", "v2", "previous_prediction", "admin_note"]
    if os.path.exists(FEEDBACK_LOG_PATH):
        df = pd.read_csv(FEEDBACK_LOG_PATH)
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns]
    return pd.DataFrame(columns=columns)


def append_feedback_entry(
    message: str,
    corrected_label: str,
    previous_prediction: str,
    admin_note: str = "",
) -> pd.DataFrame:
    """
    Protected Admin-Only Write: Appends a verified label to `feedback_dataset.csv`.
    Raises PermissionError if invoked outside an authenticated admin session.
    """
    if not is_admin_authenticated():
        raise PermissionError("Unauthorized: Admin privileges required to update training data.")

    feedback_df = load_feedback_log()
    new_row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "v1": corrected_label.strip().lower(),
                "v2": message.strip(),
                "previous_prediction": previous_prediction,
                "admin_note": admin_note.strip(),
            }
        ]
    )
    updated_df = pd.concat([feedback_df, new_row], ignore_index=True)
    updated_df.to_csv(FEEDBACK_LOG_PATH, index=False)
    return updated_df


# ------------------------------------------------------------------------------
# Model Builders, Training & Inference
# ------------------------------------------------------------------------------
def build_vectorizer(feature_name: str):
    if "Bag-of-Words" in feature_name:
        return CountVectorizer()
    if "N-grams" in feature_name:
        return TfidfVectorizer(ngram_range=(1, 2))
    return TfidfVectorizer()


def build_classifier(classifier_name: str, random_state: int = 42):
    if "Naive Bayes" in classifier_name:
        return MultinomialNB(alpha=1.0)
    if "LinearSVC" in classifier_name or "Support Vector" in classifier_name:
        return LinearSVC(random_state=random_state)
    return LogisticRegression(max_iter=1000, random_state=random_state)


def train_all_pipeline_models(df: pd.DataFrame, random_state: int = 42) -> dict:
    """Trains all 9 (Feature Extractor x Classifier) combinations for public testing."""
    working = df.copy()
    working["cleaned_text"] = working["v2"].apply(preprocess_sms)
    working["target"] = working["v1"].map({"ham": 0, "spam": 1})

    X_train, _, y_train, _ = train_test_split(
        working["cleaned_text"],
        working["target"],
        test_size=0.20,
        random_state=random_state,
        stratify=working["target"],
    )

    models = {}
    for feat_name in FEATURE_OPTIONS:
        vec = build_vectorizer(feat_name)
        X_train_vec = vec.fit_transform(X_train)
        for clf_name in CLASSIFIER_OPTIONS:
            clf = build_classifier(clf_name, random_state=random_state)
            clf.fit(X_train_vec, y_train)
            models[(feat_name, clf_name)] = {
                "feature_name": feat_name,
                "classifier_name": clf_name,
                "vectorizer": vec,
                "classifier": clf,
            }
    return models


def predict_message(
    message: str,
    pipeline: dict,
    use_nigerian_whitelist: bool = True,
) -> dict:
    """Runs Nigerian whitelist pre-filter alongside preprocessing and ML inference."""
    is_trusted, whitelist_meta = is_trusted_transaction(message)
    cleaned = preprocess_sms(message)
    vec = pipeline["vectorizer"].transform([cleaned])
    clf = pipeline["classifier"]
    pred = clf.predict(vec)[0]
    ml_label = "spam" if pred == 1 else "ham"

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(vec)[0]
        spam_prob = float(probs[1])
    elif hasattr(clf, "decision_function"):
        margin = float(clf.decision_function(vec)[0])
        spam_prob = float(1.0 / (1.0 + np.exp(-margin)))
    else:
        spam_prob = 1.0 if ml_label == "spam" else 0.0

    ml_confidence = spam_prob if ml_label == "spam" else (1.0 - spam_prob)
    override_active = bool(use_nigerian_whitelist and is_trusted)

    return {
        "label": "ham" if override_active else ml_label,
        "confidence": 1.0 if override_active else ml_confidence,
        "decision_source": "whitelist_rule" if override_active else "ml_classifier",
        "whitelist_meta": whitelist_meta,
        "is_trusted_match": is_trusted,
        "ml_label": ml_label,
        "ml_confidence": ml_confidence,
        "cleaned": cleaned,
        "spam_prob": spam_prob,
        "ham_prob": 1.0 - spam_prob,
    }


def retrain_model_with_feedback(
    base_df: pd.DataFrame,
    current_best: dict,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict, dict, dict]:
    """Protected Admin-Only Retraining: Merges `feedback_dataset.csv` and updates all 9 models."""
    if not is_admin_authenticated():
        raise PermissionError("Unauthorized: Admin privileges required for retraining.")

    feedback_df = load_feedback_log()
    combined_df = base_df[["v1", "v2"]].copy()

    if not feedback_df.empty:
        fb_clean = feedback_df[["v1", "v2"]].dropna()
        combined_df = pd.concat([combined_df, fb_clean], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=["v2"], keep="last").reset_index(drop=True)

    t0 = time.perf_counter()
    updated_summary_df, updated_best = run_comparative_benchmark(
        combined_df, random_state=random_state
    )
    updated_models = train_all_pipeline_models(combined_df, random_state=random_state)
    retrain_duration_ms = (time.perf_counter() - t0) * 1000.0

    joblib.dump(
        {
            "vectorizer": updated_best["vectorizer"],
            "classifier": updated_best["classifier"],
            "feature_name": updated_best["feature_name"],
            "classifier_name": updated_best["classifier_name"],
        },
        BEST_MODEL_PATH,
    )

    metrics = {
        "previous_accuracy": current_best["accuracy"],
        "previous_f1": current_best["f1"],
        "new_accuracy": updated_best["accuracy"],
        "new_f1": updated_best["f1"],
        "total_samples": len(combined_df),
        "feedback_samples": len(feedback_df),
        "retrain_duration_ms": round(retrain_duration_ms, 2),
    }
    return updated_summary_df, updated_best, updated_models, metrics


# ------------------------------------------------------------------------------
# Session State Initialization (Strict Default to "public")
# ------------------------------------------------------------------------------
if "user_role" not in st.session_state:
    st.session_state["user_role"] = "public"
if "admin_email" not in st.session_state:
    st.session_state["admin_email"] = ""
if "show_admin_login" not in st.session_state:
    st.session_state["show_admin_login"] = False
if "active_view" not in st.session_state:
    st.session_state["active_view"] = "SMS Spam Detector"

if "base_df" not in st.session_state:
    base_df = load_sms_dataset(BASE_DATASET_PATH)
    summary_df, best_pipeline = run_comparative_benchmark(base_df, random_state=42)
    all_models = train_all_pipeline_models(base_df, random_state=42)
    st.session_state["base_df"] = base_df
    st.session_state["summary_df"] = summary_df
    st.session_state["best_pipeline"] = best_pipeline
    st.session_state["all_models"] = all_models
    st.session_state["pending_bulk_count"] = 0
    st.session_state["last_retrain_metrics"] = None
    st.session_state["admin_review_draft"] = (
        "GTBank OTP: Your one-time password for NGN25,000 transfer is 483920. Do not share."
    )


# ------------------------------------------------------------------------------
# Global LASU Academic Header + Subtle Top-Right Admin Portal Button
# ------------------------------------------------------------------------------
header_col_main, header_col_action = st.columns([5, 1])
with header_col_main:
    st.markdown(
        """
        <div class="lasu-banner">
          <div class="lasu-kicker">
            Lagos State University (LASU) · Department of Computer Science · 300-Level Computer Science Mock Project
          </div>
          <h1 class="lasu-title">
            A Comparative Analysis of Feature Extraction Techniques for SMS Spam Classification Using Machine Learning
          </h1>
          <p class="lasu-subtitle">
            300-Level Computer Science Mock Project comparing Bag-of-Words, TF-IDF, and N-grams across Multinomial Naive Bayes, LinearSVC, and Logistic Regression.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_col_action:
    st.write("")
    if not is_admin_authenticated():
        if st.button("Admin Portal", use_container_width=True):
            st.session_state["show_admin_login"] = not st.session_state["show_admin_login"]
    else:
        st.caption(f"Admin: `{st.session_state['admin_email']}`")
        if st.button("Logout", type="secondary", use_container_width=True):
            st.session_state["user_role"] = "public"
            st.session_state["admin_email"] = ""
            st.session_state["show_admin_login"] = False
            st.session_state["active_view"] = "SMS Spam Detector"
            st.rerun()


# ------------------------------------------------------------------------------
# Sidebar: Navigation & Subtle Footer Admin Portal Trigger
# ------------------------------------------------------------------------------
with st.sidebar:
    st.header("LASU 300L Mock Project")
    nav_options = ["SMS Spam Detector", "Comparative Benchmark"]
    # Admin navigation strictly omitted unless authenticated
    if is_admin_authenticated():
        nav_options.append("Model Training & False Positive Management")

    selected_page = st.radio(
        "Workspace",
        nav_options,
        index=nav_options.index(st.session_state["active_view"])
        if st.session_state["active_view"] in nav_options
        else 0,
    )
    st.session_state["active_view"] = selected_page

    # Subtle sidebar footer admin gate (no admin controls shown when unauthenticated)
    st.divider()
    if not is_admin_authenticated():
        st.caption("Public User View")
        if st.session_state["show_admin_login"]:
            with st.form("admin_portal_login_form", clear_on_submit=True):
                st.subheader("Admin Portal Login")
                admin_email = st.text_input("Email", placeholder="name@domain.com")
                admin_pwd = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter administrator password",
                )
                login_submitted = st.form_submit_button("Sign In", type="primary")

            if login_submitted:
                if verify_admin_credentials(admin_email, admin_pwd):
                    st.session_state["user_role"] = "admin"
                    st.session_state["admin_email"] = admin_email.strip().lower()
                    st.session_state["show_admin_login"] = False
                    st.session_state["active_view"] = "Model Training & False Positive Management"
                    st.rerun()
                else:
                    st.error("Invalid administrator email or password.")
    else:
        st.success(f"Signed in as {st.session_state['admin_email']}")
        if st.button("Logout to Public View", use_container_width=True):
            st.session_state["user_role"] = "public"
            st.session_state["admin_email"] = ""
            st.session_state["active_view"] = "SMS Spam Detector"
            st.rerun()


# ------------------------------------------------------------------------------
# Optional Center Login Gate When Top-Right "Admin Portal" Is Clicked
# ------------------------------------------------------------------------------
if not is_admin_authenticated() and st.session_state["show_admin_login"]:
    with st.expander("Admin Portal Authentication", expanded=True):
        with st.form("center_admin_login_form", clear_on_submit=True):
            c_l1, c_l2 = st.columns(2)
            with c_l1:
                modal_email = st.text_input("Administrator Email", placeholder="name@domain.com")
            with c_l2:
                modal_pwd = st.text_input(
                    "Administrator Password",
                    type="password",
                    placeholder="Enter password",
                )
            col_btn1, col_btn2 = st.columns([1, 4])
            with col_btn1:
                submitted_center = st.form_submit_button("Sign In", type="primary")
            with col_btn2:
                cancelled_center = st.form_submit_button("Cancel")

        if cancelled_center:
            st.session_state["show_admin_login"] = False
            st.rerun()
        if submitted_center:
            if verify_admin_credentials(modal_email, modal_pwd):
                st.session_state["user_role"] = "admin"
                st.session_state["admin_email"] = modal_email.strip().lower()
                st.session_state["show_admin_login"] = False
                st.session_state["active_view"] = "Model Training & False Positive Management"
                st.rerun()
            else:
                st.error("Invalid administrator email or password.")


# ------------------------------------------------------------------------------
# Page 1: Public User Interface ("SMS Spam Detector")
# ------------------------------------------------------------------------------
best_pipeline = st.session_state["best_pipeline"]
summary_df = st.session_state["summary_df"]
all_models = st.session_state["all_models"]

if selected_page == "SMS Spam Detector":
    st.subheader("SMS Spam Detector")
    st.caption(
        "Switch between feature extraction techniques and ML classifiers below to observe real-time prediction and benchmark performance changes."
    )

    selected_extractor = st.radio(
        "Feature Extraction Technique",
        options=["Auto (Best Pipeline)"] + FEATURE_OPTIONS,
        horizontal=True,
    )
    use_auto = selected_extractor == "Auto (Best Pipeline)"

    selected_classifier = st.radio(
        "Machine Learning Classifier",
        options=CLASSIFIER_OPTIONS,
        horizontal=True,
        disabled=use_auto,
    )

    use_nigerian_whitelist = st.checkbox(
        "Enable Nigerian Domain Whitelist & Regex Guardrail (Banks, USSD codes, MTN/Airtel/Glo/9mobile)",
        value=True,
    )

    active_pipeline = (
        best_pipeline
        if use_auto
        else all_models[(selected_extractor, selected_classifier)]
    )

    # Display test-split benchmark metrics for the currently toggled pipeline
    matched_row = summary_df[
        (summary_df["Feature Extraction"] == active_pipeline["feature_name"])
        & (summary_df["Classifier"] == active_pipeline["classifier_name"])
    ]
    if not matched_row.empty:
        row = matched_row.iloc[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Active Pipeline", f"{active_pipeline['feature_name'].split(' ')[0]}")
        m2.metric("Accuracy", f"{row['Accuracy'] * 100:.2f}%")
        m3.metric("Precision", f"{row['Precision'] * 100:.2f}%")
        m4.metric("Recall", f"{row['Recall'] * 100:.2f}%")
        m5.metric("F1-Score", f"{row['F1-Score'] * 100:.2f}%")

    user_sms = st.text_area(
        "Enter SMS Message Text:",
        value="GTBank Alert: DR Amt: NGN15,000.00 Acct: 012***8901 Avail Bal: NGN142,300.50. Dial *737# for help.",
        height=120,
    )

    if st.button("Classify SMS Message", type="primary"):
        if not user_sms.strip():
            st.warning("Please enter an SMS message before classifying.")
        else:
            result = predict_message(
                user_sms,
                active_pipeline,
                use_nigerian_whitelist=use_nigerian_whitelist,
            )
            append_classification_log(
                message=user_sms,
                predicted_label=result["label"],
                confidence=result["confidence"],
                feature_extractor=(
                    f"Whitelist Guard ({result['whitelist_meta']['category']})"
                    if result["decision_source"] == "whitelist_rule"
                    else active_pipeline["feature_name"]
                ),
                classifier=(
                    "Nigerian Regex Rule Filter"
                    if result["decision_source"] == "whitelist_rule"
                    else active_pipeline["classifier_name"]
                ),
            )

            col1, col2, col3 = st.columns(3)
            with col1:
                if result["label"] == "spam":
                    st.error("Prediction: SPAM")
                else:
                    suffix = (
                        " [Whitelist Override]"
                        if result["decision_source"] == "whitelist_rule"
                        else ""
                    )
                    st.success(f"Prediction: HAM (Legitimate){suffix}")
            with col2:
                st.metric("Confidence Score", f"{result['confidence'] * 100:.2f}%")
            with col3:
                st.metric("Raw ML Spam Prob.", f"{result['spam_prob'] * 100:.2f}%")

            st.caption("Confidence Score Meter")
            st.progress(min(max(float(result["confidence"]), 0.0), 1.0))

            if result["decision_source"] == "whitelist_rule":
                meta = result["whitelist_meta"]
                st.info(
                    f"**Whitelist Rule Applied ({meta['category']}):** {meta['reason']} "
                    f"| Matched: `{', '.join(meta['matched_patterns'])}` "
                    f"| Raw ML output without whitelist: **{result['ml_label'].upper()}** "
                    f"({result['ml_confidence'] * 100:.2f}%)"
                )
            elif result["whitelist_meta"].get("disqualified_by_phishing_check"):
                st.warning(
                    f"**Anti-Phishing Guardrail:** {result['whitelist_meta']['reason']}"
                )

            st.markdown("**Preprocessed Text Output:**")
            st.code(result["cleaned"] or "(empty after stop-word filtering)")


# ------------------------------------------------------------------------------
# Page 2: Comparative Benchmark Summary (Public Read-Only View)
# ------------------------------------------------------------------------------
elif selected_page == "Comparative Benchmark":
    st.subheader("Feature Extraction Comparative Benchmark")
    st.markdown(
        "80/20 stratified evaluation comparing **Bag-of-Words**, **TF-IDF**, and "
        "**N-grams (Unigrams + Bigrams)** across **Multinomial Naive Bayes**, "
        "**LinearSVC**, and **Logistic Regression**."
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.bar_chart(summary_df.set_index("Classifier")[["Accuracy", "F1-Score"]])
    with col_b:
        st.bar_chart(
            summary_df.set_index("Classifier")[["Train Time (ms)", "Inference Total (ms)"]]
        )


# ------------------------------------------------------------------------------
# Page 3: Admin-Only Block ("Model Training & False Positive Management")
# ------------------------------------------------------------------------------
elif selected_page == "Model Training & False Positive Management":
    # Hard server-side RBAC guard: never render unless strictly authenticated
    if not is_admin_authenticated():
        st.error("Access Denied: Administrator authentication required.")
        st.stop()

    st.subheader("Model Training & False Positive Management")
    st.markdown(
        "Review misclassified service alerts (such as bank OTPs and delivery notifications), "
        "re-label samples securely, and append verified corrections to `feedback_dataset.csv`."
    )

    logs_df = load_classification_logs()
    feedback_df = load_feedback_log()

    c_stat1, c_stat2, c_stat3, c_stat4 = st.columns(4)
    c_stat1.metric("Base Corpus", len(st.session_state["base_df"]))
    c_stat2.metric("Logged Public Checks", len(logs_df))
    c_stat3.metric("Verified Corrections", len(feedback_df))
    c_stat4.metric("Pending Bulk Update", st.session_state["pending_bulk_count"])

    st.divider()

    # 1. Review Log of Misclassified Service Alerts
    st.markdown("### 1. Review Log of Misclassified Service Alerts")
    if logs_df.empty:
        st.info("No public classifications logged yet.")
    else:
        log_filter = st.radio(
            "Filter Logs",
            options=[
                "All Logs",
                "Service Alerts (OTP / Bank / Delivery)",
                "Predicted Spam Only",
                "Low Confidence (< 85%)",
            ],
            horizontal=True,
        )
        filtered_logs = logs_df.copy()
        if log_filter == "Service Alerts (OTP / Bank / Delivery)":
            filtered_logs = filtered_logs[
                filtered_logs["message"].astype(str).str.contains(SERVICE_ALERT_PATTERN)
            ]
        elif log_filter == "Predicted Spam Only":
            filtered_logs = filtered_logs[filtered_logs["predicted_label"] == "spam"]
        elif log_filter == "Low Confidence (< 85%)":
            filtered_logs = filtered_logs[filtered_logs["confidence"].astype(float) < 0.85]

        filtered_logs = filtered_logs.iloc[::-1].reset_index(drop=True)
        st.dataframe(filtered_logs.head(50), use_container_width=True, hide_index=True)

        if not filtered_logs.empty:
            selected_idx = st.selectbox(
                "Load a logged service alert into the Re-Label Form:",
                options=list(range(min(len(filtered_logs), 25))),
                format_func=lambda idx: (
                    f"[{filtered_logs.loc[idx, 'predicted_label'].upper()} | "
                    f"{float(filtered_logs.loc[idx, 'confidence']) * 100:.1f}%] "
                    f"{str(filtered_logs.loc[idx, 'message'])[:80]}"
                ),
            )
            if st.button("Load Selected Log for Re-Labeling"):
                st.session_state["admin_review_draft"] = str(
                    filtered_logs.loc[selected_idx, "message"]
                )
                st.rerun()

    st.divider()

    # 2. Secure Re-labeling & Dataset Append Form
    st.markdown("### 2. Re-Label Data & Append Corrected Sample to Training Set")
    corrected_msg = st.text_area(
        "Misclassified SMS Message",
        key="admin_review_draft",
        height=100,
    )

    current_pred_label = "unknown"
    if corrected_msg.strip():
        live_pred = predict_message(corrected_msg, best_pipeline, use_nigerian_whitelist=False)
        current_pred_label = live_pred["label"]
        st.info(
            f"Raw ML Best Model Prediction: **{live_pred['label'].upper()}** "
            f"({live_pred['confidence'] * 100:.2f}% confidence) | "
            f"Preprocessed: `{live_pred['cleaned']}`"
        )

    with st.form("admin_correction_form"):
        c1, c2 = st.columns(2)
        with c1:
            true_label = st.radio(
                "Assign Verified Ground-Truth Label",
                options=["ham", "spam"],
                horizontal=True,
            )
        with c2:
            update_mode = st.radio(
                "Dataset Update Mode",
                options=[
                    "Append to Training Set & Retrain Immediately",
                    "Append to Training Set Only (Queue Bulk Retrain)",
                ],
            )
        admin_note = st.text_input(
            "Admin Review Note (Optional)",
            placeholder="e.g., False positive on legitimate bank OTP alert",
        )
        submit_feedback = st.form_submit_button(
            "Append Corrected Sample to Training Set", type="primary"
        )

    if submit_feedback:
        if not corrected_msg.strip():
            st.error("Please provide an SMS message to record.")
        else:
            append_feedback_entry(
                message=corrected_msg,
                corrected_label=true_label,
                previous_prediction=current_pred_label,
                admin_note=admin_note,
            )
            if update_mode == "Append to Training Set & Retrain Immediately":
                with st.spinner("Retraining all 9 pipelines with verified correction..."):
                    new_summary, new_best, new_models, metrics = retrain_model_with_feedback(
                        st.session_state["base_df"],
                        best_pipeline,
                    )
                    st.session_state["summary_df"] = new_summary
                    st.session_state["best_pipeline"] = new_best
                    st.session_state["all_models"] = new_models
                    st.session_state["pending_bulk_count"] = 0
                    st.session_state["last_retrain_metrics"] = metrics
                st.success(
                    f"Appended to `{FEEDBACK_LOG_PATH}` and retrained! "
                    f"Accuracy: {metrics['new_accuracy']:.4f}, F1: {metrics['new_f1']:.4f} "
                    f"({metrics['retrain_duration_ms']} ms)"
                )
            else:
                st.session_state["pending_bulk_count"] += 1
                st.success(
                    f"Appended to `{FEEDBACK_LOG_PATH}` and queued for next bulk update."
                )

    st.divider()
    st.markdown("### 3. Verified Corrections Training Log (`feedback_dataset.csv`)")
    if st.button("Trigger Bulk Retrain from feedback_dataset.csv"):
        with st.spinner("Retraining all 9 pipelines from feedback log..."):
            new_summary, new_best, new_models, metrics = retrain_model_with_feedback(
                st.session_state["base_df"],
                best_pipeline,
            )
            st.session_state["summary_df"] = new_summary
            st.session_state["best_pipeline"] = new_best
            st.session_state["all_models"] = new_models
            st.session_state["pending_bulk_count"] = 0
            st.session_state["last_retrain_metrics"] = metrics
        st.success(
            f"Bulk retrain completed in {metrics['retrain_duration_ms']} ms on "
            f"{metrics['total_samples']} total records."
        )

    latest_feedback_df = load_feedback_log()
    if latest_feedback_df.empty:
        st.caption("No verified corrections logged in `feedback_dataset.csv` yet.")
    else:
        st.dataframe(latest_feedback_df, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# Global Academic Footer & Group Members Attribution
# ------------------------------------------------------------------------------
st.divider()
st.markdown(
    """
    <div style="font-size: 0.82rem; color: #475569; line-height: 1.6;">
      <strong style="color: #0F294A;">Project Group Members:</strong>
      Oseni Roqeeb Olamipo &middot;
      Raheem Mubarak Ademola &middot;
      Raheem Olarewaju Richard &middot;
      Chukwujekwu Chinemerem &middot;
      Owolabi Esther Oluwabusayo
      <br />
      Lagos State University (LASU) &middot; Department of Computer Science &middot; 300-Level Computer Science Mock Project
    </div>
    """,
    unsafe_allow_html=True,
)
