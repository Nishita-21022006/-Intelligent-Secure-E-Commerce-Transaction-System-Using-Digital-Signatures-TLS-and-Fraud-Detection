"""
explain.py
SHAP-based explainability for the chosen fraud model. Produces
per-transaction top contributing features (direction + relative
magnitude - never framed as a percentage of the fraud probability,
since SHAP values don't decompose a model's output that way) and a
global feature-importance summary plot.
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "processed")
EVAL_DIR = os.path.join(PROJECT_ROOT, "evaluation")
os.makedirs(EVAL_DIR, exist_ok=True)

with open(os.path.join(BASE_DIR, "model_metadata.json")) as f:
    METADATA = json.load(f)

FEATURE_COLUMNS = METADATA["feature_columns"]
BEST_MODEL_NAME = METADATA["best_model"]


def extract_fraud_class_values(shap_values):
    """
    Normalizes SHAP's output across API versions to a plain 2D array of
    shape (n_samples, n_features) for the positive (fraud) class.

    - Older shap: shap_values() returns a list [class_0, class_1].
    - Newer shap (0.5x+): returns a single ndarray shaped
      (n_samples, n_features, n_classes) for multi-class/binary models,
      or (n_samples, n_features) for single-output models like a
      LinearExplainer on logistic regression.
    """
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def load_model_and_explainer():
    model = joblib.load(os.path.join(BASE_DIR, "best_model.joblib"))
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    background = train_df[FEATURE_COLUMNS].sample(n=min(200, len(train_df)), random_state=42)

    if BEST_MODEL_NAME == "random_forest":
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, background)
    return model, explainer


def explain_transaction(explainer, feature_row: pd.DataFrame, top_n: int = 5) -> list:
    shap_values = explainer.shap_values(feature_row)
    values = extract_fraud_class_values(shap_values)[0]

    contributions = sorted(zip(FEATURE_COLUMNS, values), key=lambda pair: abs(pair[1]), reverse=True)
    return [
        {"feature": name, "direction": "toward fraud" if val > 0 else "away from fraud", "shap_value": float(val)}
        for name, val in contributions[:top_n]
    ]


def save_global_summary_plot():
    model, explainer = load_model_and_explainer()
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    sample = test_df[FEATURE_COLUMNS].sample(n=min(300, len(test_df)), random_state=42)

    shap_values = explainer.shap_values(sample)
    values_for_plot = extract_fraud_class_values(shap_values)

    shap.summary_plot(values_for_plot, sample, show=False)
    plt.title(f"Global feature importance - {BEST_MODEL_NAME}")
    plt.savefig(os.path.join(EVAL_DIR, "shap_global_summary.png"), bbox_inches="tight")
    plt.close()
    print(f"Saved -> {os.path.join(EVAL_DIR, 'shap_global_summary.png')}")


if __name__ == "__main__":
    save_global_summary_plot()

    model, explainer = load_model_and_explainer()
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    sample_row = test_df[test_df["is_fraud"] == 1][FEATURE_COLUMNS].head(1)
    if len(sample_row) == 0:
        sample_row = test_df[FEATURE_COLUMNS].head(1)

    explanation = explain_transaction(explainer, sample_row)
    print("\nExample transaction-level explanation (top contributing features):")
    for item in explanation:
        print(f"  {item['feature']:30s} {item['direction']:16s} (shap value: {item['shap_value']:.4f})")