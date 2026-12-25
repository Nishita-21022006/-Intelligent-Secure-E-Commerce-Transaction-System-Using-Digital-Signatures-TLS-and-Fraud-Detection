"""
build_features.py
Computes per-transaction features using ONLY information available
strictly before that transaction's timestamp, for each customer — this
is what prevents data leakage.

Output: datasets/features_full.csv
"""

import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, "synthetic_transactions.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "features_full.csv")

EPSILON = 1e-6


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)

    global_mean_amount = df["amount"].mean()
    global_std_amount = df["amount"].std()

    feature_rows = []

    for customer_id, group in df.groupby("customer_id", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        seen_devices = set()
        history_amounts = []
        prior_timestamps = []

        for _, row in group.iterrows():
            if history_amounts:
                cust_avg = float(np.mean(history_amounts))
                cust_std = float(np.std(history_amounts))
            else:
                cust_avg = global_mean_amount
                cust_std = global_std_amount

            amount_deviation = (row["amount"] - cust_avg) / (cust_std + EPSILON)

            window_start = row["timestamp"] - pd.Timedelta(hours=1)
            tx_count_last_1h = sum(1 for ts in prior_timestamps if window_start <= ts < row["timestamp"])

            if prior_timestamps:
                time_since_last_tx_seconds = (row["timestamp"] - prior_timestamps[-1]).total_seconds()
            else:
                time_since_last_tx_seconds = -1

            is_new_device = 0 if row["device_id"] in seen_devices else 1

            feature_rows.append({
                "transaction_id": row["transaction_id"],
                "customer_id": customer_id,
                "timestamp": row["timestamp"],
                "amount": row["amount"],
                "product_category": row["product_category"],
                "hour_of_day": row["timestamp"].hour,
                "day_of_week": row["timestamp"].dayofweek,
                "customer_historical_tx_count": len(history_amounts),
                "customer_avg_amount": cust_avg,
                "customer_std_amount": cust_std,
                "amount_deviation": amount_deviation,
                "time_since_last_tx_seconds": time_since_last_tx_seconds,
                "tx_count_last_1h": tx_count_last_1h,
                "is_new_device": is_new_device,
                "is_fraud": row["is_fraud"],
            })

            # Update AFTER computing this row's features, never before.
            history_amounts.append(row["amount"])
            prior_timestamps.append(row["timestamp"])
            seen_devices.add(row["device_id"])

    return pd.DataFrame(feature_rows).sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    raw_df = pd.read_csv(INPUT_PATH)
    features_df = build_features(raw_df)
    features_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Built features for {len(features_df)} transactions -> {OUTPUT_PATH}")
    print(features_df["is_fraud"].value_counts())