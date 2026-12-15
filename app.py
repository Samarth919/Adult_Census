"""Gradio app: predict whether a person earns more than $50K a year.

    python app.py            then open http://127.0.0.1:7860
"""
import os
import tempfile

import gradio as gr
import numpy as np
import pandas as pd
import xgboost

import census

MODEL, META = census.load_model()
CATEGORIES = META["categories"]
THRESHOLD = META["threshold"]
EXAMPLE_CSV = os.path.join(census.HERE, "docs", "example_batch.csv")

FEATURE_LABELS = {
    "age": "Age", "education.num": "Education", "capital.gain": "Capital gain",
    "capital.loss": "Capital loss", "hours.per.week": "Hours per week", "workclass": "Work class",
    "marital.status": "Marital status", "occupation": "Occupation", "relationship": "Relationship",
    "race": "Race", "sex": "Sex", "native.country": "Native country",
}


def _probabilities(features):
    return MODEL.predict_proba(features)[:, 1]


def _reasons(features, top=5):
    """The features that pushed this prediction up or down the most (SHAP values)."""
    contribs = MODEL.get_booster().predict(xgboost.DMatrix(features, enable_categorical=True),
                                           pred_contribs=True)[0][:-1]
    order = np.argsort(-np.abs(contribs))[:top]
    lines = []
    for i in order:
        col = features.columns[i]
        value = features.iloc[0, i]
        if col == "education.num":
            value = next((k for k, v in census.EDUCATION_LEVELS.items() if v == value), value)
        arrow = "raises" if contribs[i] > 0 else "lowers"
        lines.append(f"- **{FEATURE_LABELS[col]}** = {value} {arrow} the chance")
    return "\n".join(lines)


def predict_one(age, education, workclass, marital_status, occupation, relationship, race, sex,
                native_country, hours_per_week, capital_gain, capital_loss):
    row = pd.DataFrame([{
        "age": age, "education.num": census.EDUCATION_LEVELS[education], "workclass": workclass,
        "marital.status": marital_status, "occupation": occupation, "relationship": relationship,
        "race": race, "sex": sex, "native.country": native_country, "hours.per.week": hours_per_week,
        "capital.gain": capital_gain, "capital.loss": capital_loss,
    }])
    features = census.to_features(row, CATEGORIES)
    p = float(_probabilities(features)[0])
    verdict = ">50K" if p >= THRESHOLD else "<=50K"
    explanation = (f"**Prediction: {verdict}** (probability of >50K: {p:.1%}, "
                   f"the model says >50K from {THRESHOLD:.0%})\n\nWhat mattered most:\n{_reasons(features)}")
    return {">50K": p, "<=50K": 1 - p}, explanation


def predict_batch(file):
    """Predict for every row of a CSV with the dataset's columns. Returns the path of a CSV
    with the original columns plus the prediction, a preview, and notes about the input."""
    if file is None:
        raise gr.Error("Upload a CSV file first.")
    path = file if isinstance(file, (str, os.PathLike)) else file.name
    try:
        df = pd.read_csv(path, skipinitialspace=True, na_values="?")
    except Exception as e:
        raise gr.Error(f"Could not read the CSV: {e}")
    df.columns = [c.strip() for c in df.columns]

    if "education.num" not in df.columns and "education" in df.columns:
        df["education.num"] = df["education"].astype("string").str.strip().map(census.EDUCATION_LEVELS)
    missing = [c for c in census.FEATURES if c not in df.columns]
    if missing:
        raise gr.Error(f"Missing columns: {', '.join(missing)}. Download the example CSV to see the format.")
    if df.empty:
        raise gr.Error("The CSV has no rows.")

    notes = []
    for col in census.CATEGORICAL:
        values = df[col].dropna().astype("string").str.strip()
        unknown = sorted(set(values) - set(CATEGORIES[col]))
        if unknown:
            notes.append(f"Unknown {col} values {unknown} were treated as missing.")
    if df[census.FEATURES].isna().any().any():
        notes.append("Some cells are empty or '?'. The model handles them as missing values.")

    p = _probabilities(census.to_features(df, CATEGORIES))
    out = df.drop(columns=["income"], errors="ignore")
    out.insert(0, "Probability(>50K)", p.round(4))
    out.insert(0, "Predicted_Income", np.where(p >= THRESHOLD, ">50K", "<=50K"))

    out_path = os.path.join(tempfile.mkdtemp(), "predictions.csv")
    out.to_csv(out_path, index=False)
    summary = f"Predicted {len(out)} rows: {(p >= THRESHOLD).sum()} earn >50K."
    return out_path, out.head(10), "\n\n".join([summary] + notes)


def build_demo():
    m = META["test_metrics"]
    with gr.Blocks(title="Adult Census Income Prediction") as demo:
        gr.Markdown(
            "# Adult Census Income Prediction\n"
            "Predicts whether a person earns more than $50K a year from 1994 US census data, "
            f"with a tuned XGBoost model. On the official test set of 16,281 people: accuracy "
            f"{m['accuracy']:.1%}, ROC AUC {m['roc_auc']:.3f}. "
            "[Source on GitHub](https://github.com/Samarth919/Adult_Census)")
        with gr.Tab("One person"):
            with gr.Row():
                with gr.Column():
                    age = gr.Slider(17, 90, value=38, step=1, label="Age")
                    education = gr.Dropdown(list(census.EDUCATION_LEVELS), value="Bachelors", label="Education")
                    workclass = gr.Dropdown(CATEGORIES["workclass"], value="Private", label="Work class")
                    occupation = gr.Dropdown(CATEGORIES["occupation"], value="Prof-specialty", label="Occupation")
                    hours = gr.Slider(1, 99, value=40, step=1, label="Hours per week")
                    marital = gr.Dropdown(CATEGORIES["marital.status"], value="Married-civ-spouse", label="Marital status")
                    relationship = gr.Dropdown(CATEGORIES["relationship"], value="Husband", label="Relationship")
                with gr.Column():
                    sex = gr.Dropdown(CATEGORIES["sex"], value="Male", label="Sex")
                    race = gr.Dropdown(CATEGORIES["race"], value="White", label="Race")
                    country = gr.Dropdown(CATEGORIES["native.country"], value="United-States", label="Native country")
                    gain = gr.Number(value=0, minimum=0, label="Capital gain ($)")
                    loss = gr.Number(value=0, minimum=0, label="Capital loss ($)")
                    predict_btn = gr.Button("Predict", variant="primary")
                    label = gr.Label(label="Prediction")
                    explanation = gr.Markdown()
            predict_btn.click(
                predict_one,
                inputs=[age, education, workclass, marital, occupation, relationship, race, sex,
                        country, hours, gain, loss],
                outputs=[label, explanation])
        with gr.Tab("Batch CSV"):
            gr.Markdown("Upload a CSV with the dataset's columns (an `income` column is ignored). "
                        "Download the example below to see the format.")
            with gr.Row():
                with gr.Column():
                    file_input = gr.File(label="Upload CSV", file_types=[".csv"])
                    gr.File(value=EXAMPLE_CSV, label="Example CSV")
                    batch_btn = gr.Button("Predict all rows", variant="primary")
                with gr.Column():
                    notes = gr.Markdown()
                    output_file = gr.File(label="Download predictions")
            preview = gr.Dataframe(label="Preview (first 10 rows)")
            batch_btn.click(predict_batch, inputs=file_input, outputs=[output_file, preview, notes])
    return demo


if __name__ == "__main__":
    build_demo().launch()
