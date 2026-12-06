import re
import joblib
import numpy as np
import pandas as pd
from preprocess import prepare_features

MODEL_PATH = "models/job_detector.pkl"


def detect_heuristic_flags(text: str) -> list[str]:
    """Detect deterministic scam indicators often found in WhatsApp/Telegram job forwards."""
    flags = []
    lower_text = text.lower()

    if re.search(r"(t\.me/|telegram|@\w+|wa\.me/|whatsapp)", lower_text):
        flags.append("Off-platform messaging link/handle (Telegram/WhatsApp)")
    if re.search(r"(registration fee|security deposit|pay first|equipment check|bank details|wire transfer)", lower_text):
        flags.append("Financial/upfront payment or bank detail request")
    if re.search(r"(\$\d{3,4}\s*/\s*(day|week)|earn\s*(₹|\$|rs\.?)\s*\d{4,}\s*(daily|weekly))", lower_text):
        flags.append("Unrealistic daily/weekly payout promise")
    if re.search(r"(no interview|immediate start|no experience needed|100% guaranteed)", lower_text):
        flags.append("Urgency / no-interview recruitment bait")

    return flags


def predict_job(job_data: dict, threshold: float = 0.5) -> dict:
    """Predict scam risk for a single job posting using ML + heuristic rules."""
    pipeline = joblib.load(MODEL_PATH)
    df = pd.DataFrame([job_data])
    X = prepare_features(df)

    ml_prob = float(pipeline.predict_proba(X)[0][1])

    raw_text = " ".join(str(v) for v in job_data.values() if v is not None)
    heuristic_flags = detect_heuristic_flags(raw_text)

    boosted_prob = min(0.999, ml_prob + (0.12 * len(heuristic_flags)))

    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["clf"]
    tfidf = preprocessor.named_transformers_["tfidf"]

    text_vec = tfidf.transform(X["clean_text"])
    feature_names = np.array(tfidf.get_feature_names_out())
    tfidf_weights = clf.coef_[0][: len(feature_names)]

    contributions = text_vec.toarray()[0] * tfidf_weights
    top_indices = np.argsort(contributions)[::-1]
    keyword_flags = [feature_names[i] for i in top_indices if contributions[i] > 0][:5]

    return {
        "scam_probability": round(boosted_prob * 100, 1),
        "ml_probability": round(ml_prob * 100, 1),
        "is_fake": boosted_prob >= threshold,
        "heuristic_flags": heuristic_flags,
        "keyword_flags": keyword_flags,
    }


def predict_batch(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Score an entire DataFrame of job listings for batch CSV uploads."""
    pipeline = joblib.load(MODEL_PATH)
    work_df = df.copy()

    expected_cols = [
        "title", "company_profile", "description",
        "requirements", "benefits", "salary_range",
        "has_company_logo", "telecommuting",
    ]
    for col in expected_cols:
        if col not in work_df.columns:
            work_df[col] = 0 if col in ("has_company_logo", "telecommuting") else None

    X = prepare_features(work_df)
    probs = pipeline.predict_proba(X)[:, 1]

    work_df["scam_probability_%"] = np.round(probs * 100, 1)
    work_df["prediction"] = np.where(probs >= threshold, "High Scam Risk", "Legitimate")
    return work_df
