"""
train_fraud_models.py
Trains Logistic Regression and Random Forest fraud classifiers, evaluates
both with the full metric suite, and saves whichever performs better on
validation PR-AUC. The decision threshold (used to turn a probability
into approve/reject) is chosen per-model as whatever maximizes F1 on the
validation set, rather than a fixed 0.5 — that's standard practice and
avoids a high-AUC model looking artificially weak at a poorly-chosen
fixed cutoff.

Outputs:
  models/logistic_regression.joblib, models/random_forest.joblib
  models/best_model.joblib, models/model_metadata.json
  evaluation/metrics_report.json
  evaluation/{confusion_matrix,roc_curve,pr_curve}_{model}.png
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "processed")
EVAL_DIR = os.path.join(PROJECT_ROOT, "evaluation")
os.makedirs(EVAL_DIR, exist_ok=True)

LABEL = "is_fraud"
NON_FEATURE_COLUMNS = ["transaction_id", "customer_id", "timestamp", LABEL]


def load_split(name):
    return pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}.csv"))


def get_X_y(df):
    feature_columns = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    return df[feature_columns], df[LABEL], feature_columns


def find_best_threshold(y_true, y_proba) -> float:
    """Returns the probability cutoff that maximizes F1 on the given set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = f1_scores[:-1].argmax()
    return float(thresholds[best_idx])


def compute_metrics(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "false_positive_rate": fpr,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def save_curves(model_name, y_true, y_pred, y_proba):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title(f"Confusion matrix - {model_name}")
    plt.savefig(os.path.join(EVAL_DIR, f"confusion_matrix_{model_name}.png"), bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_true, y_proba)
    plt.title(f"ROC curve - {model_name}")
    plt.savefig(os.path.join(EVAL_DIR, f"roc_curve_{model_name}.png"), bbox_inches="tight")
    plt.close()

    PrecisionRecallDisplay.from_predictions(y_true, y_proba)
    plt.title(f"Precision-Recall curve - {model_name}")
    plt.savefig(os.path.join(EVAL_DIR, f"pr_curve_{model_name}.png"), bbox_inches="tight")
    plt.close()


def main():
    train_df, val_df, test_df = load_split("train"), load_split("val"), load_split("test")
    X_train, y_train, feature_columns = get_X_y(train_df)
    X_val, y_val, _ = get_X_y(val_df)
    X_test, y_test, _ = get_X_y(test_df)

    models = {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    all_metrics = {}
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

        val_proba = model.predict_proba(X_val)[:, 1]
        best_threshold = find_best_threshold(y_val, val_proba)
        val_pred = (val_proba >= best_threshold).astype(int)
        val_metrics = compute_metrics(y_val, val_pred, val_proba)
        val_metrics["decision_threshold"] = best_threshold

        test_proba = model.predict_proba(X_test)[:, 1]
        test_pred = (test_proba >= best_threshold).astype(int)
        test_metrics = compute_metrics(y_test, test_pred, test_proba)

        all_metrics[name] = {"validation": val_metrics, "test": test_metrics}
        save_curves(name, y_test, test_pred, test_proba)
        joblib.dump(model, os.path.join(BASE_DIR, f"{name}.joblib"))

        print(f"\n=== {name} (threshold={best_threshold:.4f}) ===")
        print(f"Validation - PR-AUC: {val_metrics['pr_auc']:.4f}  ROC-AUC: {val_metrics['roc_auc']:.4f}  F1: {val_metrics['f1_score']:.4f}")
        print(f"Test       - PR-AUC: {test_metrics['pr_auc']:.4f}  ROC-AUC: {test_metrics['roc_auc']:.4f}  "
              f"Accuracy: {test_metrics['accuracy']:.4f}  Precision: {test_metrics['precision']:.4f}  "
              f"Recall: {test_metrics['recall']:.4f}  F1: {test_metrics['f1_score']:.4f}  FPR: {test_metrics['false_positive_rate']:.4f}")

    best_name = max(all_metrics, key=lambda n: all_metrics[n]["validation"]["pr_auc"])
    joblib.dump(fitted_models[best_name], os.path.join(BASE_DIR, "best_model.joblib"))

    metadata = {
        "best_model": best_name,
        "feature_columns": feature_columns,
        "model_version": "v1",
        "decision_threshold": all_metrics[best_name]["validation"]["decision_threshold"],
    }
    with open(os.path.join(BASE_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    with open(os.path.join(EVAL_DIR, "metrics_report.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nBest model by validation PR-AUC: {best_name}")
    print("Saved -> models/best_model.joblib, models/model_metadata.json, evaluation/metrics_report.json")


if __name__ == "__main__":
    main()