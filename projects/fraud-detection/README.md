# AI-Powered Fraud Detection System

A runnable educational fraud-detection demo using Python, Pandas, NumPy, scikit-learn, XGBoost (optional) and Flask.

## Features
- Upload transaction CSV data or use generated demo transactions
- Train a fraud classifier with Random Forest or XGBoost when installed
- Flag suspicious transactions and return fraud probabilities
- Generate alerts for transactions above a configurable risk threshold
- View basic evaluation metrics

## Run
```bash
python -m venv .venv
# activate the environment
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000.

## CSV format
Expected columns: `amount`, `hour`, `transactions_last_24h`, `is_foreign`, and `is_fraud` (training label). The app can generate a synthetic demo dataset if no CSV is uploaded.

## Important
This is a portfolio/learning demo using synthetic data. It is not validated for real financial decisions and must not be used to block transactions or accuse customers.
