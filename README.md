# FinTech NLP Complaint Intelligence Platform

An NLP and data analytics platform for analyzing financial customer complaints using the CFPB Consumer Complaint Database. The system classifies complaints, predicts issue categories, estimates priority and escalation needs, generates suggested CRM support replies, and visualizes complaint trends through an interactive Streamlit dashboard.

## Project Motivation

Customer complaint handling is an important workflow in financial services and CRM teams. This project simulates how NLP can help support teams triage complaints faster, identify urgent cases, and monitor complaint patterns across financial products.

## Dataset

This project uses the CFPB Consumer Complaint Database, a public dataset of consumer complaints about financial products and services.

The dataset includes fields such as:
- Consumer complaint narrative
- Product
- Issue
- Company
- Date received
- State
- Company response

For training, the project uses complaint narratives where text is available.

## Features

- Financial complaint text classification
- Product category prediction
- Issue category prediction
- Priority estimation
- Escalation detection
- Suggested CRM support reply generation
- Interactive Streamlit dashboard
- Complaint trend visualization
- Model training summary

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- Plotly
- Joblib
- NLP
- Data Analytics

## Project Structure

```text
fintech-nlp-complaint-intelligence/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── complaints.csv
│   └── sample_complaints.csv
│
└── models/
    ├── product_classifier.joblib
    ├── issue_classifier.joblib
    └── training_summary.json