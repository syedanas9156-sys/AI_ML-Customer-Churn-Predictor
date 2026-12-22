from flask import Flask, request, render_template_string
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

app = Flask(__name__)
FEATURES = ["amount", "hour", "transactions_last_24h", "is_foreign"]

def demo_data(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(4.0, 1.0, n)
    hour = rng.integers(0, 24, n)
    recent = rng.poisson(2.2, n)
    foreign = rng.binomial(1, 0.12, n)
    score = (-5.0 + 0.018 * amount + 0.28 * (hour <= 4) +
             0.48 * recent + 1.15 * foreign)
    probability = 1 / (1 + np.exp(-score))
    fraud = rng.binomial(1, np.clip(probability, 0.01, 0.8))
    return pd.DataFrame({"amount": amount.round(2), "hour": hour,
                         "transactions_last_24h": recent, "is_foreign": foreign,
                         "is_fraud": fraud})

def train_model(data):
    x = data[FEATURES]
    y = data["is_fraud"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=180, class_weight="balanced",
                                   random_state=42, min_samples_leaf=2)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = classification_report(y_test, pred, output_dict=False, zero_division=0)
    auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]) if y_test.nunique() == 2 else float("nan")
    return model, metrics, auc

PAGE = """
<!doctype html><title>Fraud Detection Demo</title>
<style>body{font:16px Arial;max-width:900px;margin:40px auto;padding:0 18px}
.card{background:#f4f6fa;padding:18px;border-radius:10px}button{padding:10px 16px}
table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}
.alert{color:#a21caf;font-weight:bold}</style>
<h1>AI-Powered Fraud Detection</h1>
<p>Educational demo with generated transaction data.</p>
<div class="card"><form method="post"><label>Risk alert threshold:
<input name="threshold" type="number" min="0.05" max="0.99" step="0.01" value="{{ threshold }}"></label>
<button>Train and scan demo transactions</button></form></div>
{% if metrics %}<h2>Model evaluation</h2><pre>{{ metrics }}</pre><p>ROC-AUC: {{ auc }}</p>
<h2>Fraud alerts ({{ alerts|length }})</h2>
<table><tr><th>Amount</th><th>Hour</th><th>Transactions/24h</th><th>Foreign</th><th>Fraud probability</th><th>Status</th></tr>
{% for r in rows %}<tr><td>{{"%.2f"|format(r.amount)}}</td><td>{{r.hour}}</td>
<td>{{r.transactions_last_24h}}</td><td>{{r.is_foreign}}</td><td>{{"%.1f"|format(r.risk*100)}}%</td>
<td class="{{'alert' if r.alert else ''}}">{{"ALERT" if r.alert else "Review"}}</td></tr>{% endfor %}</table>{% endif %}
<p><small>Demo only. Do not use for real transaction decisions.</small></p>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    threshold = float(request.form.get("threshold", 0.65)) if request.method == "POST" else 0.65
    if request.method == "GET":
        return render_template_string(PAGE, threshold=threshold, metrics=None, auc=None, rows=[], alerts=[])
    data = demo_data()
    model, metrics, auc = train_model(data)
    sample = demo_data(30, seed=123)
    sample["risk"] = model.predict_proba(sample[FEATURES])[:, 1]
    sample["alert"] = sample["risk"] >= threshold
    rows = sample.sort_values("risk", ascending=False).to_dict("records")
    alerts = [r for r in rows if r["alert"]]
    return render_template_string(PAGE, threshold=threshold, metrics=metrics,
                                  auc=f"{auc:.3f}", rows=rows, alerts=alerts)

if __name__ == "__main__":
    app.run(debug=True)
