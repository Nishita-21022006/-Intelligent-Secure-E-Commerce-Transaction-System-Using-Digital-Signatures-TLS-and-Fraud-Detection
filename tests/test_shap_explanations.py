"""
test_shap_explanations.py
Module 7 (Explainable AI): checks the per-transaction SHAP explanations
produced by risk_engine.explain_transaction, using the real trained model.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import risk_engine

# A risky-looking transaction: large amount, new device, new customer, 3 a.m.
SAMPLE = {
    "hour_of_day": 3,
    "day_of_week": 2,
    "customer_historical_tx_count": 0,
    "customer_avg_amount": 1500.0,
    "customer_std_amount": 800.0,
    "amount_deviation": 10.6,
    "time_since_last_tx_seconds": -1,
    "tx_count_last_1h": 0,
    "is_new_device": 1,
    "amount": 9999.0,
    "product_category": "travel",
}


def test_explanation_lists_plain_language_factors_largest_first():
    factors = risk_engine.explain_transaction(SAMPLE)

    assert 1 <= len(factors) <= risk_engine.TOP_FACTORS
    for factor in factors:
        assert set(factor) == {"feature", "label", "direction", "strength", "shap_value"}
        assert factor["direction"] in {"raises_risk", "lowers_risk"}
        assert factor["strength"] in {"strong", "moderate", "slight"}
        assert factor["label"] and factor["label"] != factor["feature"]
        # Direction must agree with the sign of the SHAP value.
        assert (factor["shap_value"] > 0) == (factor["direction"] == "raises_risk")

    sizes = [abs(f["shap_value"]) for f in factors]
    assert sizes == sorted(sizes, reverse=True)
    assert factors[0]["strength"] == "strong"


def test_category_one_hot_columns_are_combined_into_one_factor():
    features = [f["feature"] for f in risk_engine.explain_transaction(SAMPLE, top_n=50)]
    assert not any(name.startswith("product_category_") for name in features)
    assert len(features) == len(set(features))


def test_shap_values_add_up_to_the_models_score():
    """SHAP is faithful: base value + all contributions = predicted fraud probability."""
    if not hasattr(risk_engine._model, "estimators_"):
        pytest.skip("additivity in probability space checked for the Random Forest only")
    X = risk_engine._build_feature_frame(SAMPLE)
    values = risk_engine._fraud_class_values(risk_engine._explainer.shap_values(X))[0]
    base = np.ravel(risk_engine._explainer.expected_value)
    base = base[1] if base.size > 1 else base[0]
    assert abs(base + values.sum() - risk_engine.score_transaction(SAMPLE)) < 1e-3


def test_explaining_does_not_change_the_score():
    before = risk_engine.score_transaction(SAMPLE)
    risk_engine.explain_transaction(SAMPLE)
    assert risk_engine.score_transaction(SAMPLE) == pytest.approx(before, abs=1e-9)


def test_stored_explanations_load_in_old_and_new_formats():
    from routes import transaction_routes

    def row(stored):
        return SimpleNamespace(fraud_result=SimpleNamespace(shap_explanation_json=stored))

    # Rows saved before SHAP was added: a plain list of rule reasons.
    assert transaction_routes._fraud_details(row(json.dumps(["Amount is 7.5x"]))) == (["Amount is 7.5x"], [])

    factor = {"feature": "amount", "label": "Order amount of ₹9,999", "direction": "raises_risk",
              "strength": "strong", "shap_value": 0.2}
    new = json.dumps({"rule_reasons": ["New device"], "shap_top_factors": [factor]})
    assert transaction_routes._fraud_details(row(new)) == (["New device"], [factor])

    assert transaction_routes._fraud_details(SimpleNamespace(fraud_result=None)) == ([], [])
