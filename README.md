# 🕵️ Fake Job Posting Detector

An end-to-end NLP and Machine Learning web application that screens job listings, WhatsApp/Telegram forwards, and bulk CSV/ZIP datasets for recruitment fraud.

## 🚀 Key Features
- **Hybrid Fraud Detection:** Combines a **Class-Balanced Logistic Regression** classifier (`0.8654` validation PR-AUC) trained on **1–2 n-gram TF-IDF** text features and structured metadata signals with deterministic **Regex Rules** for off-platform redirects (`t.me/`, `wa.me/`, Telegram `@handles`), upfront fee requests, and unrealistic payout promises.
- **Explainable Inline Red-Flag Highlighter:** Highlights suspicious ML keywords and rule-based scam phrases directly inside the pasted job message alongside a visual risk meter (`0%–100%`).
- **Three Scanning Modes:**
  1. **⚡ Quick Paste Scan:** Single-box screening for raw WhatsApp, Telegram, or LinkedIn messages.
  2. **📋 Detailed Job Form:** Structured analysis incorporating metadata signals (`has_company_logo`, `telecommuting`, company profile presence).
  3. **📂 Batch CSV/ZIP Upload & Analytics:** Scans bulk postings, visualizes risk distribution across five tiers, filters flagged listings, and exports scored CSV reports.
- **Interactive Sensitivity Control:** Sidebar threshold slider (`20%–80%`) for tuning precision vs. recall dynamically.

## 🛠️ Tech Stack
- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`)
- **Rule Engine & Explainability:** Python Regular Expressions (`re`), HTML/CSS token highlighting
- **Web Interface & Serialization:** Streamlit, Joblib

## ⚙️ Local Setup & Run
```bash
git clone https://github.com/maha11-sri/fake-job-detector.git
cd fake-job-detector
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
