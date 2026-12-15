"""Shared code: download and clean the UCI Adult data, and load the trained model."""
import io
import json
import os
import urllib.request
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MODEL_DIR = os.path.join(HERE, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.json")
META_PATH = os.path.join(MODEL_DIR, "metadata.json")
UCI_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education.num", "marital.status",
    "occupation", "relationship", "race", "sex", "capital.gain", "capital.loss",
    "hours.per.week", "native.country", "income",
]
CATEGORICAL = ["workclass", "marital.status", "occupation", "relationship", "race", "sex", "native.country"]
NUMERIC = ["age", "education.num", "capital.gain", "capital.loss", "hours.per.week"]
# Not used as features:
#   fnlwgt     census sampling weight (how many people a row stands for), not a fact about the person
#   education  the same information as education.num
FEATURES = NUMERIC + CATEGORICAL


def download_data():
    """Fetch the official UCI train (32,561 rows) and test (16,281 rows) files once."""
    os.makedirs(DATA_DIR, exist_ok=True)
    train_path, test_path = os.path.join(DATA_DIR, "adult.data"), os.path.join(DATA_DIR, "adult.test")
    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        print(f"Downloading {UCI_URL}")
        with urllib.request.urlopen(UCI_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for name in ("adult.data", "adult.test"):
            with open(os.path.join(DATA_DIR, name), "wb") as f:
                f.write(archive.read(name))
    return train_path, test_path


def load_split(path):
    """Read a UCI file. "?" marks a missing value; the test file has a header line and
    labels ending in a period (">50K.")."""
    df = pd.read_csv(path, names=COLUMNS, skipinitialspace=True, na_values="?",
                     comment="|", skip_blank_lines=True)
    df["income"] = df["income"].str.rstrip(".")
    return df


def load_data():
    train_path, test_path = download_data()
    return load_split(train_path), load_split(test_path)


def to_features(df, categories):
    """Model input: the feature columns, categoricals with the training category list.
    Values not in that list (or missing) become NaN, which XGBoost treats as missing."""
    X = df[FEATURES].copy()
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in CATEGORICAL:
        values = X[col].astype("string").str.strip()
        values = values.where(values.isin(categories[col]))
        X[col] = pd.Categorical(values, categories=categories[col])
    return X


def target(df):
    return (df["income"] == ">50K").astype(int)


def load_model():
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


# Years-of-education code used by the dataset, for each education level.
EDUCATION_LEVELS = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5, "10th": 6, "11th": 7,
    "12th": 8, "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11, "Assoc-acdm": 12,
    "Bachelors": 13, "Masters": 14, "Prof-school": 15, "Doctorate": 16,
}
