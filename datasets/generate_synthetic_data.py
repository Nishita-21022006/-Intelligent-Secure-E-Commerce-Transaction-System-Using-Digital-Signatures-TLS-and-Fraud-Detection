"""
generate_synthetic_data.py
Creates a synthetic e-commerce transaction dataset mirroring the live
`transactions` schema, with fraud patterns that OVERLAP with normal
behavior (smaller amount spikes, fraud sometimes from a known device,
fraud sometimes at normal hours) — a classifier that hits ~100% on this
data would indicate a problem, not success. Realistic fraud detection
sits in the 90-95% range on most metrics, not 100%.

Output: datasets/synthetic_transactions.csv
"""

import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(BASE_DIR, "synthetic_transactions.csv")

N_CUSTOMERS = 500
N_NORMAL_TRANSACTIONS = 25000
FRAUD_RATE = 0.03
START_DATE = datetime(2026, 1, 1)
END_DATE = datetime(2026, 6, 30)
PRODUCT_CATEGORIES = ["electronics", "groceries", "clothing", "travel", "luxury", "books", "home"]

customers = []
for cust_id in range(1, N_CUSTOMERS + 1):
    baseline_mean = np.random.uniform(300, 5000)
    # Wider natural variance (up to 45% of mean) -> normal transactions
    # occasionally land in the same range fraud does, by design.
    baseline_std = baseline_mean * np.random.uniform(0.15, 0.45)
    n_known_devices = np.random.randint(1, 4)
    known_devices = [f"device-{cust_id}-{i}" for i in range(n_known_devices)]
    customers.append({
        "customer_id": cust_id,
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "known_devices": known_devices,
    })

total_seconds = int((END_DATE - START_DATE).total_seconds())


def random_timestamp():
    return START_DATE + timedelta(seconds=random.randint(0, total_seconds))


def random_normal_timestamp():
    ts = random_timestamp()
    hour = int(np.clip(np.random.normal(15, 4), 0, 23))
    return ts.replace(hour=hour, minute=random.randint(0, 59), second=random.randint(0, 59))


def random_fraud_timestamp():
    """Fraud leans toward unusual hours but isn't exclusively nocturnal —
    about half of fraud happens during normal shopping hours, since real
    fraudsters don't always strike at 3am."""
    if random.random() < 0.5:
        ts = random_timestamp()
        hour = random.choice([0, 1, 2, 3, 4, 23])
        return ts.replace(hour=hour, minute=random.randint(0, 59), second=random.randint(0, 59))
    return random_normal_timestamp()


rows = []
transaction_id = 1
n_fraud = int(N_NORMAL_TRANSACTIONS * FRAUD_RATE / (1 - FRAUD_RATE))

for _ in range(N_NORMAL_TRANSACTIONS):
    customer = random.choice(customers)
    amount = max(50, np.random.normal(customer["baseline_mean"], customer["baseline_std"]))
    rows.append({
        "transaction_id": transaction_id,
        "customer_id": customer["customer_id"],
        "timestamp": random_normal_timestamp(),
        "amount": round(amount, 2),
        "product_category": random.choice(PRODUCT_CATEGORIES),
        "device_id": random.choice(customer["known_devices"]),
        "is_fraud": 0,
    })
    transaction_id += 1

for _ in range(n_fraud):
    customer = random.choice(customers)
    # Smaller, overlapping spike (1.3x-3.5x instead of 3x-10x) -> a
    # meaningful fraction of fraud amounts fall inside the normal range.
    spike_multiplier = np.random.uniform(1.3, 3.5)
    amount = customer["baseline_mean"] * spike_multiplier

    # Half of fraud reuses a device the customer already owns (an
    # account-takeover scenario), not always a brand-new device.
    if random.random() < 0.5:
        device = random.choice(customer["known_devices"])
    else:
        device = f"device-{customer['customer_id']}-fraud-{random.randint(1000,9999)}"

    rows.append({
        "transaction_id": transaction_id,
        "customer_id": customer["customer_id"],
        "timestamp": random_fraud_timestamp(),
        "amount": round(amount, 2),
        "product_category": random.choice(PRODUCT_CATEGORIES),
        "device_id": device,
        "is_fraud": 1,
    })
    transaction_id += 1

df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
df["transaction_id"] = range(1, len(df) + 1)

df.to_csv(OUTPUT_PATH, index=False)
print(f"Generated {len(df)} transactions ({df['is_fraud'].sum()} fraudulent, "
      f"{df['is_fraud'].mean()*100:.2f}%) -> {OUTPUT_PATH}")