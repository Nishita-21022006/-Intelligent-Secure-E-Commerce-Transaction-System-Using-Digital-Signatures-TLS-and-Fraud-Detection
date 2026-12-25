from fraud_rules import evaluate_rules


def test_large_amount_relative_to_average_flagged():
    result = evaluate_rules(amount=6000, customer_avg_amount=1000, hour_of_day=14, is_new_device=False, tx_count_last_1h=1)
    assert result.flagged is True
    assert any("average spend" in reason for reason in result.reasons)


def test_normal_transaction_not_flagged():
    result = evaluate_rules(amount=1000, customer_avg_amount=1000, hour_of_day=14, is_new_device=False, tx_count_last_1h=1)
    assert result.flagged is False
    assert result.reasons == []


def test_unusual_hour_flagged():
    result = evaluate_rules(amount=1000, customer_avg_amount=1000, hour_of_day=3, is_new_device=False, tx_count_last_1h=1)
    assert result.flagged is True


def test_new_device_flagged():
    result = evaluate_rules(amount=1000, customer_avg_amount=1000, hour_of_day=14, is_new_device=True, tx_count_last_1h=1)
    assert result.flagged is True


def test_high_velocity_flagged():
    result = evaluate_rules(amount=1000, customer_avg_amount=1000, hour_of_day=14, is_new_device=False, tx_count_last_1h=5)
    assert result.flagged is True