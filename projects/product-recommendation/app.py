from fastapi import FastAPI, HTTPException
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="AI Product Recommendation API", version="1.0.0")

# Small illustrative user-product interaction dataset.
INTERACTIONS = pd.DataFrame([
    ("u1","phone",5),("u1","case",4),("u1","charger",5),("u1","headphones",1),
    ("u2","phone",5),("u2","case",5),("u2","charger",4),("u2","laptop",2),
    ("u3","laptop",5),("u3","mouse",5),("u3","keyboard",4),("u3","phone",1),
    ("u4","laptop",4),("u4","mouse",5),("u4","keyboard",5),("u4","headphones",3),
    ("u5","headphones",5),("u5","speaker",4),("u5","phone",2),("u5","charger",1),
    ("u6","speaker",5),("u6","headphones",4),("u6","laptop",2),("u6","mouse",1),
], columns=["user_id", "product_id", "rating"])

def recommendation_engine(user_id: str, limit: int = 5):
    matrix = INTERACTIONS.pivot_table(index="user_id", columns="product_id",
                                      values="rating", fill_value=0)
    if user_id not in matrix.index:
        raise KeyError(user_id)
    similarities = cosine_similarity(matrix)
    users = list(matrix.index)
    target_idx = users.index(user_id)
    sim = pd.Series(similarities[target_idx], index=users).drop(user_id)
    weighted = matrix.T.dot(sim).div(sim.abs().sum() or 1)
    seen = set(INTERACTIONS.loc[INTERACTIONS.user_id == user_id, "product_id"])
    candidates = weighted.drop(labels=list(seen), errors="ignore").sort_values(ascending=False)
    return [{"product_id": product, "score": round(float(score), 3)}
            for product, score in candidates.head(limit).items()]

@app.get("/")
def home():
    return {"message": "AI Product Recommendation API", "docs": "/docs",
            "sample_users": sorted(INTERACTIONS.user_id.unique().tolist())}

@app.get("/recommend/{user_id}")
def recommend(user_id: str, limit: int = 5):
    if limit < 1 or limit > 20:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 20")
    try:
        results = recommendation_engine(user_id, limit)
    except KeyError:
        raise HTTPException(status_code=404, detail="User not found in demo interactions")
    return {"user_id": user_id, "recommendations": results,
            "note": "Scores are demo similarity scores, not calibrated probabilities."}

@app.get("/health")
def health():
    return {"status": "ok"}
