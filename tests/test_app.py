"""Run with:  pytest"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
import gradio as gr  # noqa: E402


def one(**overrides):
    person = dict(age=38, education="Bachelors", workclass="Private", marital_status="Married-civ-spouse",
                  occupation="Exec-managerial", relationship="Husband", race="White", sex="Male",
                  native_country="United-States", hours_per_week=50, capital_gain=0, capital_loss=0)
    person.update(overrides)
    return app.predict_one(**person)


def test_single_prediction_has_probabilities_and_reasons():
    label, text = one()
    assert abs(label[">50K"] + label["<=50K"] - 1) < 1e-6
    assert "What mattered most" in text and "**" in text


def test_obvious_cases():
    high, _ = one(capital_gain=20000, education="Doctorate")
    low, _ = one(age=19, education="11th", marital_status="Never-married", relationship="Own-child",
                 occupation="Handlers-cleaners", hours_per_week=20)
    assert high[">50K"] > 0.9
    assert low[">50K"] < 0.05


def run_batch(tmp_path, df):
    path = tmp_path / "in.csv"
    df.to_csv(path, index=False)
    out_path, preview, notes = app.predict_batch(str(path))
    return pd.read_csv(out_path), preview, notes


def test_batch_keeps_text_values_and_drops_income(tmp_path):
    example = pd.read_csv(app.EXAMPLE_CSV)
    out, preview, notes = run_batch(tmp_path, example)
    assert len(out) == len(example) and len(preview) == 10
    assert "income" not in out.columns
    assert set(out["Predicted_Income"]) <= {">50K", "<=50K"}
    assert out["workclass"].dropna().isin(app.CATEGORIES["workclass"]).all()  # text, not codes
    assert "Predicted 20 rows" in notes
    # On these labelled rows the model should be mostly right.
    assert (out["Predicted_Income"] == example["income"]).mean() >= 0.75


def test_batch_handles_unknown_values_missing_values_and_spaces(tmp_path):
    df = pd.read_csv(app.EXAMPLE_CSV).head(3)
    df.loc[0, "workclass"] = "Freelance"
    df.loc[1, "occupation"] = "?"
    df["sex"] = " " + df["sex"]
    out, _, notes = run_batch(tmp_path, df)
    assert len(out) == 3
    assert "Unknown workclass values ['Freelance']" in notes
    assert "missing" in notes


def test_batch_accepts_education_text_only(tmp_path):
    df = pd.read_csv(app.EXAMPLE_CSV).head(3).drop(columns=["education.num"])
    out, _, _ = run_batch(tmp_path, df)
    assert len(out) == 3


def test_batch_reports_missing_columns(tmp_path):
    df = pd.read_csv(app.EXAMPLE_CSV).drop(columns=["age", "sex"])
    with pytest.raises(gr.Error, match="Missing columns: age, sex"):
        run_batch(tmp_path, df)
