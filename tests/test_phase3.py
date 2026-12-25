import pandas as pd

from build_features import build_features


def test_first_transaction_has_no_history():
    df = pd.DataFrame([
        {"transaction_id": 1, "customer_id": 1, "timestamp": "2026-01-01 10:00:00",
         "amount": 500.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
        {"transaction_id": 2, "customer_id": 1, "timestamp": "2026-01-02 10:00:00",
         "amount": 520.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
    ])
    features = build_features(df)
    first_row = features.iloc[0]
    assert first_row["customer_historical_tx_count"] == 0
    assert first_row["time_since_last_tx_seconds"] == -1
    assert first_row["is_new_device"] == 1


def test_second_transaction_never_sees_its_own_amount():
    df = pd.DataFrame([
        {"transaction_id": 1, "customer_id": 1, "timestamp": "2026-01-01 10:00:00",
         "amount": 500.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
        {"transaction_id": 2, "customer_id": 1, "timestamp": "2026-01-02 10:00:00",
         "amount": 520.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
    ])
    features = build_features(df)
    second_row = features.iloc[1]
    # Must equal the FIRST transaction's amount (500.0), never 520.0 —
    # this is the no-leakage guarantee.
    assert second_row["customer_historical_tx_count"] == 1
    assert second_row["customer_avg_amount"] == 500.0
    assert second_row["is_new_device"] == 0


def test_new_device_detected():
    df = pd.DataFrame([
        {"transaction_id": 1, "customer_id": 1, "timestamp": "2026-01-01 10:00:00",
         "amount": 500.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
        {"transaction_id": 2, "customer_id": 1, "timestamp": "2026-01-02 10:00:00",
         "amount": 520.0, "product_category": "electronics", "device_id": "d2", "is_fraud": 0},
    ])
    features = build_features(df)
    assert features.iloc[1]["is_new_device"] == 1


def test_velocity_window_counts_only_prior_hour():
    df = pd.DataFrame([
        {"transaction_id": 1, "customer_id": 1, "timestamp": "2026-01-01 10:00:00",
         "amount": 500.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
        {"transaction_id": 2, "customer_id": 1, "timestamp": "2026-01-01 10:30:00",
         "amount": 500.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
        {"transaction_id": 3, "customer_id": 1, "timestamp": "2026-01-01 12:00:00",
         "amount": 500.0, "product_category": "electronics", "device_id": "d1", "is_fraud": 0},
    ])
    features = build_features(df)
    assert features.iloc[1]["tx_count_last_1h"] == 1
    assert features.iloc[2]["tx_count_last_1h"] == 0