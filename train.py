"""Compare models with cross-validation, tune XGBoost, test it once on the official
UCI test set, and save the model, its metrics and the charts.

    python train.py
"""
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

import census

SEED = 42
DOCS_DIR = os.path.join(census.HERE, "docs")
warnings.filterwarnings("ignore", category=UserWarning)


def xgb_model(**params):
    return XGBClassifier(enable_categorical=True, tree_method="hist", eval_metric="logloss",
                         random_state=SEED, n_jobs=-1, **params)


def candidate_models():
    """Each model gets the input it handles best."""
    one_hot = ColumnTransformer([
        ("num", StandardScaler(), census.NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), census.CATEGORICAL),
    ])
    ordinal = ColumnTransformer([
        ("num", "passthrough", census.NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), census.CATEGORICAL),
    ])
    forest = make_pipeline(ordinal, RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                           random_state=SEED, n_jobs=-1))
    return {
        "Logistic Regression": make_pipeline(one_hot, LogisticRegression(max_iter=2000)),
        "Random Forest": forest,
        "XGBoost (default settings)": xgb_model(),
        "Stacked RF + XGBoost": StackingClassifier(
            [("rf", forest), ("xgb", xgb_model())], final_estimator=LogisticRegression(), cv=5),
    }


def main():
    os.makedirs(census.MODEL_DIR, exist_ok=True)
    os.makedirs(DOCS_DIR, exist_ok=True)
    train_df, test_df = census.load_data()
    categories = {c: sorted(train_df[c].dropna().unique().tolist()) for c in census.CATEGORICAL}
    X_train, y_train = census.to_features(train_df, categories), census.target(train_df)
    X_test, y_test = census.to_features(test_df, categories), census.target(test_df)
    print(f"Train {len(X_train)} rows, test {len(X_test)} rows, "
          f"{int(train_df.isna().any(axis=1).sum())} training rows have a missing value")

    # 1. Compare models with 5-fold cross-validation on the training set only.
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    comparison = {}
    for name, model in candidate_models().items():
        scores = cross_validate(model, X_train, y_train, cv=folds, scoring=["roc_auc", "accuracy"])
        comparison[name] = {"cv_roc_auc": round(scores["test_roc_auc"].mean(), 4),
                            "cv_accuracy": round(scores["test_accuracy"].mean(), 4)}
        print(f"{name:28s} CV AUC {comparison[name]['cv_roc_auc']:.4f}  accuracy {comparison[name]['cv_accuracy']:.4f}")

    # 2. Tune XGBoost, the strongest single model.
    search = RandomizedSearchCV(
        xgb_model(),
        {"n_estimators": [200, 400, 700], "max_depth": [3, 4, 5, 6], "learning_rate": [0.03, 0.05, 0.1],
         "subsample": [0.8, 1.0], "colsample_bytree": [0.7, 0.9, 1.0], "min_child_weight": [1, 3, 5]},
        n_iter=25, cv=folds, scoring="roc_auc", random_state=SEED)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    comparison["XGBoost (tuned)"] = {"cv_roc_auc": round(search.best_score_, 4),
                                     "cv_accuracy": round(cross_validate(model, X_train, y_train, cv=folds, scoring="accuracy")["test_score"].mean(), 4)}
    print(f"{'XGBoost (tuned)':28s} CV AUC {search.best_score_:.4f}  {search.best_params_}")

    # 3. Decision threshold: only 24% earn >50K, so 0.5 misses many of them. Pick the
    #    threshold with the best F1 on out-of-fold predictions (never on the test set).
    oof = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    thresholds = np.round(np.arange(0.2, 0.71, 0.01), 2)
    threshold = float(thresholds[np.argmax([f1_score(y_train, oof >= t) for t in thresholds])])
    print(f"Decision threshold: {threshold}")

    # 4. One final check on the official test set.
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    test_metrics = {
        "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba), "accuracy_at_0.5": accuracy_score(y_test, proba >= 0.5),
    }
    test_metrics = {k: round(float(v), 4) for k, v in test_metrics.items()}
    print("Test set:", test_metrics)

    # 5. Fairness check: does the model find high earners equally well in each group?
    fairness = {}
    for col in ("sex", "race"):
        frame = pd.DataFrame({"group": test_df[col], "actual": y_test, "pred": pred})
        fairness[col] = {
            group: {"people": int(len(g)), "actual_over_50k": round(g.actual.mean(), 3),
                    "predicted_over_50k": round(g.pred.mean(), 3),
                    "recall": round(g.pred[g.actual == 1].mean(), 3),
                    "precision": round(g.actual[g.pred == 1].mean(), 3)}
            for group, g in frame.groupby("group") if len(g) >= 300
        }
    print("Fairness:", json.dumps(fairness, indent=1))

    save_charts(model, X_test, y_test, proba, pred)
    model.save_model(census.MODEL_PATH)
    meta = {
        "categories": categories, "features": census.FEATURES, "threshold": threshold,
        "best_params": search.best_params_, "cv_comparison": comparison, "test_metrics": test_metrics,
        "fairness": fairness, "xgboost_version": xgboost.__version__,
    }
    with open(census.META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {census.MODEL_PATH} and {census.META_PATH}")


def save_charts(model, X_test, y_test, proba, pred):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["<=50K", ">50K"],
                                            cmap="Blues", ax=axes[0], colorbar=False)
    axes[0].set_title("Confusion matrix (test set)")
    RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1], name="XGBoost")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set_title("ROC curve (test set)")
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS_DIR, "evaluation.png"), dpi=110)
    plt.close(fig)

    # Mean |SHAP value| per feature: how much each feature moves predictions on average.
    contribs = model.get_booster().predict(xgboost.DMatrix(X_test, enable_categorical=True), pred_contribs=True)
    importance = pd.Series(np.abs(contribs[:, :-1]).mean(axis=0), index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance.plot.barh(ax=ax, color="#1E5A8A")
    ax.set_xlabel("mean |SHAP value| (impact on the log-odds of >50K)")
    ax.set_title("What drives the predictions")
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS_DIR, "shap_importance.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
