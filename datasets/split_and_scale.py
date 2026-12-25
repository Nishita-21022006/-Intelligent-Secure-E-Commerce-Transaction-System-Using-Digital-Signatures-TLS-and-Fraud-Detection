"""
split_and_scale.py
Time-based train/val/test split (no shuffling, so no future information
leaks into earlier folds) plus scaling/encoding fit ONLY on the training
set.

Output:
  datasets/processed/train.csv, val.csv, test.csv
  models/feature_scaler.joblib, models/category_encoder.joblib
"""

import os

import joblib
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
INPUT_PATH = os.path.join(BASE_DIR, "features_full.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

NUMERIC_FEATURES = [
    "hour_of_day", "day_of_week", "customer_historical_tx_count",
    "customer_avg_amount", "customer_std_amount", "amount_deviation",
    "time_since_last_tx_seconds", "tx_count_last_1h", "is_new_device", "amount",
]
CATEGORICAL_FEATURES = ["product_category"]
LABEL = "is_fraud"

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    n = len(df)
    train_end = int(n * TRAIN_FRACTION)
    val_end = int(n * (TRAIN_FRACTION + VAL_FRACTION))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    print(f"Train: {len(train_df)} ({train_df[LABEL].mean()*100:.2f}% fraud)")
    print(f"Val:   {len(val_df)} ({val_df[LABEL].mean()*100:.2f}% fraud)")
    print(f"Test:  {len(test_df)} ({test_df[LABEL].mean()*100:.2f}% fraud)")

    scaler = StandardScaler().fit(train_df[NUMERIC_FEATURES])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train_df[CATEGORICAL_FEATURES])

    def transform(split_df: pd.DataFrame) -> pd.DataFrame:
        numeric_df = pd.DataFrame(
            scaler.transform(split_df[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES, index=split_df.index
        )
        cat_encoded = encoder.transform(split_df[CATEGORICAL_FEATURES])
        cat_df = pd.DataFrame(cat_encoded, columns=encoder.get_feature_names_out(CATEGORICAL_FEATURES), index=split_df.index)
        return pd.concat([
            split_df[["transaction_id", "customer_id", "timestamp"]], numeric_df, cat_df, split_df[[LABEL]]
        ], axis=1)

    transform(train_df).to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    transform(val_df).to_csv(os.path.join(PROCESSED_DIR, "val.csv"), index=False)
    transform(test_df).to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "feature_scaler.joblib"))
    joblib.dump(encoder, os.path.join(MODELS_DIR, "category_encoder.joblib"))

    print(f"Saved processed splits -> {PROCESSED_DIR}")
    print(f"Saved scaler/encoder -> {MODELS_DIR}")


if __name__ == "__main__":
    main()