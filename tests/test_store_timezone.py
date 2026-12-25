"""
test_store_timezone.py
Hour-of-day and day-of-week features must use the store's local time
(IST), the same way the synthetic training data models shoppers' hours.
"""

from datetime import datetime, timezone

import risk_engine


def test_utc_morning_is_converted_to_india_time():
    # 03:30 UTC is 09:00 in India: a normal shopping hour, not a 3 a.m. "fraud hour".
    local = risk_engine.to_store_time(datetime(2026, 12, 7, 3, 30, tzinfo=timezone.utc))
    assert (local.hour, local.minute) == (9, 0)


def test_day_of_week_follows_local_time():
    # Sunday 20:00 UTC is already Monday 01:30 in India.
    sunday_utc = datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc)
    assert sunday_utc.weekday() == 6
    local = risk_engine.to_store_time(sunday_utc)
    assert local.weekday() == 0 and local.hour == 1


def test_naive_timestamps_are_treated_as_utc():
    local = risk_engine.to_store_time(datetime(2026, 12, 7, 3, 30))
    assert local.hour == 9


def test_shap_label_names_the_store_timezone():
    raw = {"hour_of_day": 9}
    assert "IST" in risk_engine._describe("hour_of_day", raw)
