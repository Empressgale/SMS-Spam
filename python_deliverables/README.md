# A Comparative Analysis of Feature Extraction Techniques for SMS Spam Classification Using Machine Learning

**Lagos State University (LASU) — Department of Computer Science — 300-Level Computer Science Mock Project**

**Project Group Members:** Oseni Roqeeb Olamipo, Raheem Mubarak Ademola, Raheem Olarewaju Richard, Chukwujekwu Chinemerem, and Owolabi Esther Oluwabusayo.

## Project Deliverables

- `sms_spam_comparative_analysis.py` — Standalone reproducible Python pipeline (dataset loading, NLTK preprocessing, 80/20 stratified split, 3x3 feature extraction vs. classifier benchmark, runtime profiling, Matplotlib export, and CLI inference).
- `nigerian_sms_whitelist.py` — Domain-specific Nigerian bank/fintech, USSD shortcode (`*901#`, `*737#`, `*966#`, `*894#`, `*919#`, `*945#`, `*310#`–`*777#`), and MNO (`MTN`, `Airtel`, `Glo`, `9mobile`) regex whitelist filter with anti-phishing checks and `classify_sms_hybrid(...)`.
- `SMS_Spam_Comparative_Analysis.ipynb` — Structured Jupyter Notebook for the 300-Level Computer Science Mock Project.
- `streamlit_app.py` — Interactive Streamlit dashboard & real-time Ham/Spam classifier with Nigerian whitelist guardrail, public RBAC separation, and a password-gated **Model Training & False Positive Management** dashboard (`feedback_dataset.csv` logging + dynamic retraining).
- `gradio_app.py` — Interactive Gradio inference demo using the best-performing pipeline.
- `requirements.txt` — Exact Python package dependencies.

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run full comparative benchmark & generate charts/CSV
python sms_spam_comparative_analysis.py

# 2. Test the Nigerian Bank / USSD / MNO whitelist pre-filter directly
python nigerian_sms_whitelist.py

# 3. Launch Streamlit dashboard (with optional custom admin password)
THESIS_ADMIN_PASSWORD="your-admin-password" streamlit run streamlit_app.py

# 4. Launch Gradio interactive classifier
python gradio_app.py
```

If using the official UCI SMS Spam Collection `spam.csv`, place it in this directory renamed as `sms_spam_collection.csv` with `v1` (ham/spam) and `v2` (message) columns.
