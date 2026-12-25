"""
replay_protection.py
Reusable timestamp and nonce validation used wherever a signed client
payload must be protected against replay (key registration challenges
now; transaction submission in a later phase).
"""

from datetime import datetime, timezone

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

import models

# How far a client timestamp may drift from server time and still be accepted.
TIMESTAMP_TOLERANCE_SECONDS = 120


def validate_timestamp(client_timestamp: datetime, tolerance_seconds: int = TIMESTAMP_TOLERANCE_SECONDS) -> bool:
    """
    Returns True if client_timestamp is within tolerance_seconds of the
    server's current UTC time, in either direction — clock drift, not just
    staleness, matters for signed requests.
    """
    if client_timestamp.tzinfo is None:
        client_timestamp = client_timestamp.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    return abs((now - client_timestamp).total_seconds()) <= tolerance_seconds


def check_and_record_nonce(db: Session, customer_id: int, nonce: str) -> bool:
    """
    Atomically checks whether (customer_id, nonce) has been used before and,
    if not, records it. Returns True on first use, False if the nonce was
    already used (a replay attempt). The database's unique constraint on
    nonces.nonce is the real source of truth under concurrent requests —
    the query above is an optimization, not the only line of defense.
    """
    existing = db.query(models.Nonce).filter(models.Nonce.nonce == nonce).first()
    if existing is not None:
        return False

    record = models.Nonce(nonce=nonce, customer_id=customer_id)
    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return False
    return True