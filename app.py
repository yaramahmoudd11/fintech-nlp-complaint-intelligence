import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


PRODUCT_MODEL_PATH = Path("models/product_classifier.joblib")
ISSUE_MODEL_PATH = Path("models/issue_classifier.joblib")
SAMPLE_DATA_PATH = Path("data/sample_complaints.csv")
TRAINING_SUMMARY_PATH = Path("models/training_summary.json")


def clean_text(text: str) -> str:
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


@st.cache_resource
def load_models():
    if not PRODUCT_MODEL_PATH.exists() or not ISSUE_MODEL_PATH.exists():
        return None, None

    product_model = joblib.load(PRODUCT_MODEL_PATH)
    issue_model = joblib.load(ISSUE_MODEL_PATH)
    return product_model, issue_model


@st.cache_data
def load_sample_data():
    if SAMPLE_DATA_PATH.exists():
        return pd.read_csv(SAMPLE_DATA_PATH)
    return pd.DataFrame()


def get_prediction_with_confidence(model, text: str):
    prediction = model.predict([text])[0]

    confidence = None
    if hasattr(model.named_steps["classifier"], "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        confidence = float(np.max(probabilities))

    return prediction, confidence


def estimate_priority(text: str, product: str, issue: str) -> str:
    high_keywords = [
        "fraud",
        "identity theft",
        "stolen",
        "unauthorized",
        "scam",
        "lawsuit",
        "court",
        "bankruptcy",
        "foreclosure",
        "eviction",
        "harassment",
        "threat",
        "urgent",
        "blocked account",
        "account locked",
        "money stolen",
        "charged twice",
        "deducted",
    ]

    medium_keywords = [
        "late",
        "delayed",
        "refund",
        "dispute",
        "incorrect",
        "error",
        "not working",
        "unable",
        "cannot access",
        "fees",
        "interest",
        "payment failed",
        "customer service",
    ]

    combined = f"{text} {product} {issue}".lower()

    if any(keyword in combined for keyword in high_keywords):
        return "High"
    if any(keyword in combined for keyword in medium_keywords):
        return "Medium"
    return "Low"


def detect_urgency(text: str) -> str:
    urgent_terms = [
        "urgent",
        "immediately",
        "as soon as possible",
        "emergency",
        "critical",
        "today",
        "cannot wait",
        "legal action",
    ]

    angry_terms = [
        "angry",
        "frustrated",
        "terrible",
        "worst",
        "unacceptable",
        "disappointed",
        "complaint",
        "ignored",
    ]

    text_lower = text.lower()

    if any(term in text_lower for term in urgent_terms):
        return "Urgent"
    if any(term in text_lower for term in angry_terms):
        return "Negative / Frustrated"
    return "Neutral"


def needs_escalation(priority: str, product: str, issue: str) -> str:
    product_issue_text = f"{product} {issue}".lower()

    escalation_terms = [
        "fraud",
        "identity theft",
        "credit reporting",
        "debt collection",
        "mortgage",
        "foreclosure",
        "unauthorized",
        "account access",
        "incorrect information",
    ]

    if priority == "High":
        return "Yes"
    if priority == "Medium" and any(term in product_issue_text for term in escalation_terms):
        return "Yes"
    return "No"


def generate_support_reply(product: str, issue: str, priority: str, escalation: str) -> str:
    if escalation == "Yes":
        return (
            f"Thank you for contacting us. We understand that your concern related to "
            f"{product.lower()} and {issue.lower()} is important. We have marked your case "
            f"as {priority.lower()} priority and will escalate it to the responsible team for "
            "further review. Our support team will follow up with you as soon as possible."
        )

    return (
        f"Thank you for reaching out. We have received your complaint related to "
        f"{product.lower()} and {issue.lower()}. Your case has been marked as "
        f"{priority.lower()} priority. Our team will review the details and provide the required support."
    )


def show_training_summary():
    if TRAINING_SUMMARY_PATH.exists():
        with open(TRAINING_SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)

        st.subheader("Model Training Summary")
        col1, col2 = st.columns(2)

        product = summary.get("product_classifier", {})
        issue = summary.get("issue_classifier", {})

        col1.metric("Product Model Accuracy", product.get("accuracy", "N/A"))
        col1.metric("Product Rows Used", product.get("rows_used", "N/A"))

        col2.metric("Issue Model Accuracy", issue.get("accuracy", "N/A"))
        col2.metric("Issue Rows Used", issue.get("rows_used", "N/A"))


def analytics_dashboard(df: pd.DataFrame):
    st.subheader("Complaint Analytics Dashboard")

    if df.empty:
        st.warning("No sample data found. Train the model first to generate data/sample_complaints.csv.")
        return

    if "product" in df.columns:
        product_counts = df["product"].value_counts().head(10).reset_index()
        product_counts.columns = ["Product", "Count"]

        fig = px.bar(
            product_counts,
            x="Count",
            y="Product",
            orientation="h",
            title="Top Complaint Products",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    if "issue" in df.columns:
        issue_counts = df["issue"].value_counts().head(10).reset_index()
        issue_counts.columns = ["Issue", "Count"]

        fig = px.bar(
            issue_counts,
            x="Count",
            y="Issue",
            orientation="h",
            title="Top Complaint Issues",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sample Complaints")
    st.dataframe(df.head(50), use_container_width=True)


st.set_page_config(
    page_title="FinTech NLP Complaint Intelligence",
    page_icon="💬",
    layout="wide",
)

st.title("💬 FinTech NLP Complaint Intelligence Platform")
st.write(
    "An NLP and data analytics platform for classifying financial customer complaints, "
    "estimating priority, detecting escalation needs, generating CRM support replies, "
    "and visualizing complaint trends."
)

product_model, issue_model = load_models()
sample_df = load_sample_data()

if product_model is None or issue_model is None:
    st.error(
        "Models not found. Please run `python train_model.py --sample-size 50000` first."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(["Complaint Analyzer", "Analytics Dashboard", "Model Details"])

with tab1:
    st.subheader("Analyze a Customer Complaint")

    example_text = (
        "My bank account was locked after an unauthorized transaction. "
        "I contacted support multiple times but no one helped me recover my money."
    )

    complaint_text = st.text_area(
        "Enter complaint narrative:",
        value=example_text,
        height=180,
    )

    if st.button("Analyze Complaint"):
        cleaned = clean_text(complaint_text)

        product, product_conf = get_prediction_with_confidence(product_model, cleaned)
        issue, issue_conf = get_prediction_with_confidence(issue_model, cleaned)

        priority = estimate_priority(cleaned, product, issue)
        urgency = detect_urgency(cleaned)
        escalation = needs_escalation(priority, product, issue)
        reply = generate_support_reply(product, issue, priority, escalation)

        st.subheader("Prediction Results")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Predicted Product", product)
        col2.metric("Predicted Issue", issue)
        col3.metric("Priority", priority)
        col4.metric("Escalation Needed", escalation)

        col5, col6 = st.columns(2)
        col5.metric("Product Confidence", f"{product_conf:.2%}" if product_conf else "N/A")
        col6.metric("Issue Confidence", f"{issue_conf:.2%}" if issue_conf else "N/A")

        st.info(f"Detected tone/urgency: {urgency}")

        st.subheader("Suggested CRM Support Reply")
        st.success(reply)

        st.subheader("Cleaned Text Used by Model")
        st.code(cleaned)

with tab2:
    analytics_dashboard(sample_df)

with tab3:
    show_training_summary()

    st.subheader("Project Architecture")
    st.markdown(
        """
        **Pipeline**
        1. Load CFPB financial complaint narratives.
        2. Clean text and remove missing narratives.
        3. Train TF-IDF + Logistic Regression classifiers.
        4. Predict complaint product and issue.
        5. Estimate priority and escalation using business rules.
        6. Generate suggested CRM support replies.
        7. Visualize complaint trends in a Streamlit dashboard.

        **Use Cases**
        - CRM complaint triage
        - Customer support automation
        - FinTech complaint analytics
        - Escalation detection
        - Product and issue monitoring
        """
    )