from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import prepare_features


def train_model(data_path: str = "data/fake_job_postings.csv", model_out: str = "models/job_detector.pkl"):
    df = pd.read_csv(data_path)
    X = prepare_features(df)
    y = df["fraudulent"]

    # Stratified split keeps the 5% scam ratio identical in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = [
        "missing_company_profile",
        "missing_salary",
        "has_company_logo",
        "telecommuting",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english"), "clean_text"),
            ("num", "passthrough", numeric_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Evaluate on unseen test set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print("=== Test Set Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Real (0)", "Fake (1)"]))
    print(f"PR-AUC Score: {average_precision_score(y_test, y_prob):.4f}")

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_out)
    print(f"Model saved successfully to {model_out}")


if __name__ == "__main__":
    train_model()