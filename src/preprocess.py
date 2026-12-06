import re
import pandas as pd


def clean_text(text: str) -> str:
    """Lowercase text and remove HTML tags, URLs, and extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<.*?>", " ", text)             # Strip HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # Strip URLs
    text = re.sub(r"[^a-zA-Z\s]", " ", text)       # Keep letters only
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer structured signals and combine cleaned text fields."""
    data = df.copy()

    # 1. Domain-driven binary flags (scam posts often omit company info & salary)
    data["missing_company_profile"] = data["company_profile"].isna().astype(int)
    data["missing_salary"] = data["salary_range"].isna().astype(int)
    data["has_company_logo"] = data["has_company_logo"].fillna(0).astype(int)
    data["telecommuting"] = data["telecommuting"].fillna(0).astype(int)

    # 2. Combine all text columns into one unified document per job
    text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
    for col in text_cols:
        data[col] = data[col].fillna("")

    raw_combined = (
        data["title"] + " "
        + data["company_profile"] + " "
        + data["description"] + " "
        + data["requirements"] + " "
        + data["benefits"]
    )
    data["clean_text"] = raw_combined.apply(clean_text)

    feature_cols = [
        "clean_text",
        "missing_company_profile",
        "missing_salary",
        "has_company_logo",
        "telecommuting",
    ]
    return data[feature_cols]