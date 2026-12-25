"""
risk_engine.py
Loads the trained fraud model, scaler, and encoder from Phase 4 and
scores a transaction's feature values at request time. Also explains
each score with SHAP (Module 7).

UNIT NOTE: Phase 3/4 training data used amounts in plain rupees. The
live system stores amount_minor in paise (as required), so amounts are
converted to rupees (divided by 100) before scoring, to match the units
the scaler was fit on.

SHAP NOTE: a SHAP value is a feature's push on this one prediction,
relative to the model's average prediction. Values are shown as a
direction ("raises risk" / "lowers risk") and a relative strength, never
as a percentage of the fraud probability.
"""

import json
import logging
import os
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # backend/
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

with open(os.path.join(MODELS_DIR, "model_metadata.json")) as f:
    METADATA = json.load(f)

DECISION_THRESHOLD = METADATA["decision_threshold"]
FEATURE_COLUMNS = METADATA["feature_columns"]  # exact column order used in training

NUMERIC_FEATURES = [
    "hour_of_day", "day_of_week", "customer_historical_tx_count",
    "customer_avg_amount", "customer_std_amount", "amount_deviation",
    "time_since_last_tx_seconds", "tx_count_last_1h", "is_new_device", "amount",
]
CATEGORICAL_FEATURES = ["product_category"]

_model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
_scaler = joblib.load(os.path.join(MODELS_DIR, "feature_scaler.joblib"))
_encoder = joblib.load(os.path.join(MODELS_DIR, "category_encoder.joblib"))

HIGH_RISK_PROBABILITY = 0.75  # documented fixed cutoff for HELD_FOR_REVIEW

# The training data models shoppers' LOCAL time (normal orders peak around
# 15:00; fraud leans towards 23:00-04:59). Hour/day features must therefore
# be computed in the store's local time, not UTC: in UTC, an ordinary
# 09:30 IST purchase would look like a 04:00 "fraud hour". India has no
# daylight saving, so a fixed offset is exact. Override via .env if needed.
STORE_UTC_OFFSET_MINUTES = int(os.environ.get("STORE_UTC_OFFSET_MINUTES", "330"))
STORE_TIMEZONE_LABEL = os.environ.get("STORE_TIMEZONE_LABEL", "IST")
STORE_TIMEZONE = timezone(timedelta(minutes=STORE_UTC_OFFSET_MINUTES), STORE_TIMEZONE_LABEL)


def to_store_time(ts: datetime) -> datetime:
    """Convert a timestamp to the store's local time (naive values are treated as UTC)."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(STORE_TIMEZONE)
TOP_FACTORS = 4


def _build_feature_frame(raw_features: dict) -> pd.DataFrame:
    """Scale/encode exactly as in training, keeping the training column names."""
    numeric_df = pd.DataFrame([{k: raw_features[k] for k in NUMERIC_FEATURES}])
    numeric_scaled = _scaler.transform(numeric_df)

    cat_df = pd.DataFrame([{k: raw_features[k] for k in CATEGORICAL_FEATURES}])
    cat_encoded = _encoder.transform(cat_df)

    X = np.hstack([numeric_scaled, cat_encoded])
    # Named columns match what the model was fitted on (also silences
    # sklearn's "X does not have valid feature names" warning).
    return pd.DataFrame(X, columns=FEATURE_COLUMNS)


def score_transaction(raw_features: dict) -> float:
    proba = _model.predict_proba(_build_feature_frame(raw_features))[0, 1]
    return float(proba)


def classify_risk(ml_probability: float, rule_flagged: bool) -> str:
    """
    A rule-based flag can escalate an otherwise medium-probability
    transaction, but never downgrades a high ML probability - the
    stricter of the two signals wins.
    """
    if ml_probability >= HIGH_RISK_PROBABILITY or (rule_flagged and ml_probability >= DECISION_THRESHOLD):
        return "HIGH"
    if ml_probability >= DECISION_THRESHOLD or rule_flagged:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------- SHAP

def _create_explainer():
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed; transactions will be scored without explanations")
        return None
    try:
        if hasattr(_model, "estimators_"):  # Random Forest (the selected model)
            return shap.TreeExplainer(_model)
        # Logistic Regression fallback: an all-zero background is the training
        # mean for the standardised numeric features.
        background = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        return shap.LinearExplainer(_model, background)
    except Exception:
        logger.exception("Could not build the SHAP explainer")
        return None


_explainer = _create_explainer()


def _fraud_class_values(shap_values) -> np.ndarray:
    """Normalise SHAP output across versions to shape (n_samples, n_features), fraud class."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    return arr[:, :, 1] if arr.ndim == 3 else arr


DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _describe(feature: str, raw: dict) -> str:
    """Plain-language description of a feature, using this transaction's real (unscaled) values."""
    if feature == "amount":
        return f"Order amount of ₹{raw['amount']:,.0f}"
    if feature == "is_new_device":
        return ("Placed from a device this customer hasn't used before" if raw["is_new_device"]
                else "Placed from a device this customer has used before")
    if feature == "hour_of_day":
        return f"Placed at {int(raw['hour_of_day']):02d}:00 store time ({STORE_TIMEZONE_LABEL})"
    if feature == "day_of_week":
        return f"Placed on a {DAY_NAMES[int(raw['day_of_week']) % 7]}"
    if feature == "customer_historical_tx_count":
        n = int(raw["customer_historical_tx_count"])
        return "First order from this customer" if n == 0 else f"{n} earlier order{'s' if n != 1 else ''} from this customer"
    if feature == "customer_avg_amount":
        if int(raw["customer_historical_tx_count"]) == 0:
            return "No spending history yet (a typical average was assumed)"
        return f"Customer's average order of ₹{raw['customer_avg_amount']:,.0f}"
    if feature == "customer_std_amount":
        return "How much this customer's order amounts usually vary"
    if feature == "amount_deviation":
        return "How far this amount is from the customer's usual spend"
    if feature == "time_since_last_tx_seconds":
        seconds = raw["time_since_last_tx_seconds"]
        if seconds is None or seconds < 0:
            return "No previous order to compare timing with"
        if seconds < 120:
            n = int(seconds)
            return f"Only {n} second{'s' if n != 1 else ''} since the previous order"
        if seconds < 7200:
            return f"{int(seconds // 60)} minutes since the previous order"
        return f"{seconds / 3600:.0f} hours since the previous order"
    if feature == "tx_count_last_1h":
        n = int(raw["tx_count_last_1h"])
        return f"{n} other order{'s' if n != 1 else ''} in the past hour"
    if feature == "product_category":
        return f"Product category: {raw['product_category']}"
    return feature


def explain_transaction(raw_features: dict, top_n: int = TOP_FACTORS) -> list[dict]:
    """
    Top SHAP factors behind this transaction's score, largest first.
    The one-hot category columns are combined into a single
    "product_category" factor so the explanation reads naturally.
    Returns [] if SHAP is unavailable; scoring never depends on this.
    """
    if _explainer is None:
        return []
    try:
        values = _fraud_class_values(_explainer.shap_values(_build_feature_frame(raw_features)))[0]
    except Exception:
        logger.exception("SHAP explanation failed")
        return []

    combined: dict[str, float] = {}
    for column, value in zip(FEATURE_COLUMNS, values):
        key = "product_category" if column.startswith("product_category_") else column
        combined[key] = combined.get(key, 0.0) + float(value)

    ranked = sorted(combined.items(), key=lambda kv: abs(kv[1]), reverse=True)
    ranked = [(k, v) for k, v in ranked if abs(v) >= 1e-4][:top_n]
    if not ranked:
        return []

    largest = abs(ranked[0][1])
    factors = []
    for feature, value in ranked:
        share = abs(value) / largest
        factors.append({
            "feature": feature,
            "label": _describe(feature, raw_features),
            "direction": "raises_risk" if value > 0 else "lowers_risk",
            "strength": "strong" if share >= 0.6 else "moderate" if share >= 0.25 else "slight",
            "shap_value": round(value, 4),
        })
    return factors
