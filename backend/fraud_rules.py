"""
fraud_rules.py
Simple, interpretable rule-based fraud checks, used alongside the ML
model in the hybrid fraud detection system. These rules are deliberately
conservative and explainable — they catch obvious patterns and give a
plain-language reason, independent of any model's probability score.
Thresholds are documented, not tuned against the dataset, so a human
reviewer can audit the logic directly.
"""

from dataclasses import dataclass, field

LARGE_AMOUNT_MULTIPLIER = 5.0   # amount more than 5x customer's own average
UNUSUAL_HOUR_START = 0
UNUSUAL_HOUR_END = 5
HIGH_VELOCITY_THRESHOLD = 3     # more than 3 transactions in the last hour


@dataclass
class RuleBasedResult:
    flagged: bool
    reasons: list = field(default_factory=list)


def evaluate_rules(
    amount: float,
    customer_avg_amount: float,
    hour_of_day: int,
    is_new_device: bool,
    tx_count_last_1h: int,
) -> RuleBasedResult:
    reasons = []

    if customer_avg_amount > 0 and amount > customer_avg_amount * LARGE_AMOUNT_MULTIPLIER:
        reasons.append(f"Amount is {amount / customer_avg_amount:.1f}x this customer's average spend")

    if UNUSUAL_HOUR_START <= hour_of_day <= UNUSUAL_HOUR_END:
        reasons.append(f"Transaction occurred at an unusual hour ({hour_of_day}:00)")

    if is_new_device:
        reasons.append("Transaction made from a device never used by this customer before")

    if tx_count_last_1h > HIGH_VELOCITY_THRESHOLD:
        reasons.append(f"{tx_count_last_1h} transactions from this customer in the last hour")

    return RuleBasedResult(flagged=len(reasons) > 0, reasons=reasons)