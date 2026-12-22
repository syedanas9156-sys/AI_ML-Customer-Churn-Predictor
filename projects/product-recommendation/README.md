# AI-Based Product Recommendation System

A small recommendation API using Python, Pandas, scikit-learn, collaborative filtering and FastAPI. Includes an in-memory demo dataset so it runs without a database.

## Features
- Recommend products using user-item interaction similarity
- Use cosine similarity between users (user-based collaborative filtering)
- Return top-N unseen products for a customer
- Optional MySQL connection settings for future integration

## Run
```bash
python -m venv .venv
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
Open http://127.0.0.1:8000/docs.

## MySQL integration
Set `MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`, and `MYSQL_DATABASE` environment variables and install `mysql-connector-python` to connect your own data. The default demo uses an included sample interaction matrix.

## Limitations
The sample data is illustrative. Real recommendations require representative, consented interaction data and offline/online evaluation.
