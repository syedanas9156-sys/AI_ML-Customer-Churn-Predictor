import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Predictor")
st.write("Upload a customer dataset, select its churn label, train a classification model, and inspect evaluation metrics.")

uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV file to get started.")
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

if df.empty or len(df.columns) < 2:
    st.error("The dataset must contain rows and at least two columns.")
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head(20), use_container_width=True)
st.caption(f"{len(df):,} rows · {len(df.columns)} columns")

target = st.selectbox("Select the target column (churn label)", options=list(df.columns))
if df[target].isna().all():
    st.error("The selected target column contains no usable values.")
    st.stop()

data = df.dropna(subset=[target]).copy()
X = data.drop(columns=[target])
y_raw = data[target].astype(str)
if X.empty:
    st.error("Select a target column while keeping at least one feature column.")
    st.stop()

classes = sorted(y_raw.unique().tolist())
if len(classes) < 2:
    st.error("The target must contain at least two classes.")
    st.stop()
if len(classes) > 20:
    st.warning("This app is intended for classification targets with a manageable number of classes.")

st.write("**Target classes:**", ", ".join(classes))
test_size = st.slider("Test data (%)", min_value=10, max_value=40, value=20, step=5)
model_choice = st.selectbox("Model", ["Random Forest", "Logistic Regression"])

if st.button("Train model", type="primary"):
    if y_raw.value_counts().min() < 2:
        st.error("Each target class needs at least two rows for a stratified train/test split.")
        st.stop()

    y = LabelEncoder().fit_transform(y_raw)
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipe, categorical_cols))
    preprocessor = ColumnTransformer(transformers=transformers)

    if model_choice == "Random Forest":
        classifier = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    else:
        classifier = LogisticRegression(max_iter=1000, class_weight="balanced")

    pipeline = Pipeline([("preprocess", preprocessor), ("model", classifier)])
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size / 100, random_state=42, stratify=y
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None

        st.subheader("Model evaluation")
        metrics = st.columns(4)
        metrics[0].metric("Accuracy", f"{accuracy_score(y_test, predictions):.3f}")
        metrics[1].metric("Precision (weighted)", f"{precision_score(y_test, predictions, average='weighted', zero_division=0):.3f}")
        metrics[2].metric("Recall (weighted)", f"{recall_score(y_test, predictions, average='weighted', zero_division=0):.3f}")
        metrics[3].metric("F1 (weighted)", f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.3f}")

        if probabilities is not None:
            try:
                auc = roc_auc_score(y_test, probabilities[:, 1]) if len(classes) == 2 else roc_auc_score(y_test, probabilities, multi_class="ovr", average="weighted")
                st.metric("ROC-AUC", f"{auc:.3f}")
            except ValueError:
                st.caption("ROC-AUC unavailable for this test split.")

        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_test, predictions)
        st.dataframe(pd.DataFrame(cm, index=[f"Actual {c}" for c in classes], columns=[f"Predicted {c}" for c in classes]))

        report = classification_report(y_test, predictions, target_names=classes, zero_division=0, output_dict=True)
        st.subheader("Classification report")
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

        result = X_test.copy()
        result["actual"] = LabelEncoder().fit(y_raw).transform(y_raw.loc[X_test.index])
        result["predicted"] = predictions
        result["actual_label"] = result["actual"].map(dict(enumerate(classes)))
        result["predicted_label"] = result["predicted"].map(dict(enumerate(classes)))
        st.download_button("Download test predictions CSV", result.to_csv(index=False).encode("utf-8"), "churn_predictions.csv", "text/csv")

        if model_choice == "Random Forest":
            try:
                feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
                importances = pipeline.named_steps["model"].feature_importances_
                importance_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False).head(20)
                st.subheader("Top feature importances")
                st.bar_chart(importance_df.set_index("feature"))
            except Exception:
                st.info("Feature importance could not be displayed for this dataset.")
    except Exception as exc:
        st.error(f"Training failed: {exc}")
