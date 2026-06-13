import os
import re
import json
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


DATA_PATH = Path("data/complaints.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

TEXT_COL_CANDIDATES = [
    "Consumer complaint narrative",
    "consumer_complaint_narrative",
    "narrative",
    "complaint_text",
]

PRODUCT_COL_CANDIDATES = [
    "Product",
    "product",
]

ISSUE_COL_CANDIDATES = [
    "Issue",
    "issue",
]


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Find the first matching column name from a list of possible names."""
    existing = {col.lower().strip(): col for col in df.columns}
    for candidate in candidates:
        key = candidate.lower().strip()
        if key in existing:
            return existing[key]
    return None


def clean_text(text: str) -> str:
    """Basic text cleaning for complaint narratives."""
    if pd.isna(text):
        return ""

    text = str(text)
    text = text.replace("XXXX", " ")
    text = text.replace("XX", " ")
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?$%-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_dataset(sample_size: int = 50000) -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Please place the CFPB complaints CSV file at data/complaints.csv"
        )

    print("Loading dataset in chunks...")

    header_df = pd.read_csv(DATA_PATH, nrows=5, low_memory=False)

    text_col = find_column(header_df, TEXT_COL_CANDIDATES)
    product_col = find_column(header_df, PRODUCT_COL_CANDIDATES)
    issue_col = find_column(header_df, ISSUE_COL_CANDIDATES)

    if text_col is None:
        raise ValueError(
            "Could not find complaint narrative column. "
            f"Expected one of: {TEXT_COL_CANDIDATES}. "
            f"Found columns: {list(header_df.columns)}"
        )
    if product_col is None:
        raise ValueError(
            "Could not find product column. "
            f"Expected one of: {PRODUCT_COL_CANDIDATES}. "
            f"Found columns: {list(header_df.columns)}"
        )
    if issue_col is None:
        raise ValueError(
            "Could not find issue column. "
            f"Expected one of: {ISSUE_COL_CANDIDATES}. "
            f"Found columns: {list(header_df.columns)}"
        )

    print(f"Text column: {text_col}")
    print(f"Product column: {product_col}")
    print(f"Issue column: {issue_col}")

    needed_cols = [text_col, product_col, issue_col]
    chunks = []
    collected = 0

    for chunk in pd.read_csv(
        DATA_PATH,
        usecols=needed_cols,
        chunksize=20000,
        low_memory=False,
        on_bad_lines="skip"
    ):
        # Important: rename by original column names, not by order
        chunk = chunk.rename(
            columns={
                text_col: "text",
                product_col: "product",
                issue_col: "issue",
            }
        )

        chunk = chunk[["text", "product", "issue"]].copy()

        chunk["text"] = chunk["text"].fillna("").apply(clean_text)
        chunk["product"] = chunk["product"].fillna("").astype(str)
        chunk["issue"] = chunk["issue"].fillna("").astype(str)

        chunk = chunk[chunk["text"].str.len() > 40]
        chunk = chunk[chunk["product"].str.len() > 0]
        chunk = chunk[chunk["issue"].str.len() > 0]

        if not chunk.empty:
            chunks.append(chunk)
            collected += len(chunk)

        print(f"Collected valid rows: {collected:,}")

        if collected >= sample_size:
            break

    if not chunks:
        raise ValueError("No valid complaint narratives found in the dataset.")

    df = pd.concat(chunks, ignore_index=True)

    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)

    print(f"Dataset ready: {len(df):,} rows")
    print("\nSample labels check:")
    print(df[["product", "issue"]].head())

    return df

def train_classifier(df: pd.DataFrame, target_col: str, model_name: str) -> dict:
    print(f"\nTraining {model_name}...")

    X = df["text"]
    y = df[target_col]

    counts = y.value_counts()

    # Keep classes with enough examples
    valid_classes = counts[counts >= 30].index
    mask = y.isin(valid_classes)
    X = X[mask]
    y = y[mask]

    # Keep top classes to make the demo cleaner and faster
    top_classes = y.value_counts().head(10).index
    mask = y.isin(top_classes)
    X = X[mask]
    y = y[mask]

    print(f"Target column: {target_col}")
    print(f"Rows used for {model_name}: {len(X):,}")
    print("Classes used:")
    print(y.value_counts())

    if len(y.unique()) < 2:
        raise ValueError(f"Not enough classes to train {model_name}.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    stop_words="english",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, zero_division=0)

    print(f"{model_name} accuracy: {accuracy:.4f}")
    print(report)

    model_path = MODELS_DIR / f"{model_name}.joblib"
    joblib.dump(pipeline, model_path)

    metrics = {
        "model_name": model_name,
        "target": target_col,
        "accuracy": round(float(accuracy), 4),
        "classes": sorted(list(y.unique())),
        "rows_used": int(len(X)),
        "model_path": str(model_path),
    }

    with open(MODELS_DIR / f"{model_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics
def save_sample_data(df: pd.DataFrame) -> None:
    sample_path = Path("data/sample_complaints.csv")
    sample = df.sample(min(2000, len(df)), random_state=42)
    sample.to_csv(sample_path, index=False)
    print(f"Saved demo sample to {sample_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=50000)
    args = parser.parse_args()

    df = load_dataset(sample_size=args.sample_size)

    product_metrics = train_classifier(df, target_col="product", model_name="product_classifier")
    issue_metrics = train_classifier(df, target_col="issue", model_name="issue_classifier")

    save_sample_data(df)

    summary = {
        "product_classifier": product_metrics,
        "issue_classifier": issue_metrics,
    }

    with open(MODELS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print("Saved models inside models/")


if __name__ == "__main__":
    main()