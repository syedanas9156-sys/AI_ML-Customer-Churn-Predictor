# AI/ML Customer Churn Predictor

A Streamlit machine-learning application that trains a classification model on a customer dataset supplied as a CSV file.

## Features
- Upload a customer CSV dataset
- Select the column that represents the churn label
- Preprocess numeric and categorical features
- Train a Random Forest or Logistic Regression classifier
- Review accuracy, weighted precision, recall, F1 score, confusion matrix, and classification report
- View ROC-AUC when it is supported by the test split
- Download test-set predictions as CSV
- Inspect Random Forest feature importance

## Requirements
- Python 3.9 or later
- Packages listed in `requirements.txt`

## Run locally
```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit and upload a CSV file. Choose the target column that contains the churn outcome (for example, Yes/No or 1/0).

## Dataset notes
- The target column should contain at least two classes.
- Rows with missing target values are excluded.
- Features may be numeric or categorical.
- Model scores depend on the uploaded dataset and train/test split. No fixed accuracy is guaranteed.

## Project structure
```
.
├── app.py
├── requirements.txt
└── README.md
```

## Disclaimer
This is an educational analytics project. Review data quality, class balance, privacy, and model performance before using predictions in a real business process.
