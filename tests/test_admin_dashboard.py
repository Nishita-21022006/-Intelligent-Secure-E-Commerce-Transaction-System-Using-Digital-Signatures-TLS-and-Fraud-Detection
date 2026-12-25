"""
test_admin_dashboard.py
Module 9 (admin dashboard): all-time summary counts, the audit log
endpoint, login auditing, and admin-only access.
Uses its own in-memory database, so the real data/app.db is never touched.
"""

import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import models
import risk_engine
from database import Base, get_db
from main import app

engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)

PASSWORD = "Correct-Horse-42"


@pytest.fixture
def client():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    # Restore whatever override other test modules installed, so they keep
    # using their own test database after this one finishes.
    previous = app.dependency_overrides.get(get_db)
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = previous


def register(client, username):
    response = client.post("/auth/register", json={
        "username": username, "email": f"{username}@mail.com", "password": PASSWORD,
    })
    assert response.status_code == 201, response.text
    return response.json()["id"]


def login(client, username, password=PASSWORD):
    return client.post("/auth/login", json={"username": username, "password": password})


def headers_for(client, username):
    response = login(client, username)
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def make_admin(username):
    db = TestingSession()
    user = db.query(models.User).filter(models.User.username == username).first()
    user.role = models.UserRole.ADMIN
    db.commit()
    db.close()


def add_transaction(db, customer_id, product_id, status, nonce, rule_flag=False, ml_probability=100):
    tx = models.Transaction(
        customer_id=customer_id, product_id=product_id, amount_minor=79900, nonce=nonce,
        client_timestamp=datetime.now(timezone.utc), signature_b64="sig",
        canonical_payload=json.dumps({"quantity": 1}), key_id="key", status=status, risk_score=10,
    )
    db.add(tx)
    db.commit()
    db.add(models.FraudResult(transaction_id=tx.id, rule_based_flag=rule_flag, ml_probability=ml_probability))
    db.commit()
    return tx.id


def setup_admin_and_customer(client):
    register(client, "boss")
    make_admin("boss")
    customer_id = register(client, "shopper")
    return headers_for(client, "boss"), customer_id


def test_summary_counts_all_transactions_suspicious_and_blocked(client):
    admin_headers, customer_id = setup_admin_and_customer(client)
    S = models.TransactionStatus
    above_threshold = int(risk_engine.DECISION_THRESHOLD * 10000) + 1

    db = TestingSession()
    product = models.Product(name="Mouse", price_minor=79900, category="electronics", stock=10)
    db.add(product)
    db.commit()
    add_transaction(db, customer_id, product.id, S.APPROVED, "n1")
    add_transaction(db, customer_id, product.id, S.APPROVED, "n2")
    add_transaction(db, customer_id, product.id, S.OTP_PENDING, "n3", rule_flag=True)
    add_transaction(db, customer_id, product.id, S.HELD_FOR_REVIEW, "n4", ml_probability=above_threshold)
    add_transaction(db, customer_id, product.id, S.REJECTED, "n5")
    for reason in ("invalid signature", "nonce reuse (replay attempt)"):
        db.add(models.AuditLog(actor_user_id=customer_id, action="TRANSACTION_REJECTED",
                               detail_json=json.dumps({"reason": reason})))
    db.commit()
    db.close()

    response = client.get("/transactions/admin/summary", headers=admin_headers)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "total_transactions": 5,
        "approved": 2,
        "otp_pending": 1,
        "held_for_review": 1,
        "rejected": 1,
        "expired": 0,
        "suspicious": 2,         # one rule-flagged, one above the ML threshold
        "blocked_attempts": 2,   # never became transactions
    }


def test_login_attempts_are_recorded_without_the_password(client):
    admin_headers, _ = setup_admin_and_customer(client)
    assert login(client, "shopper", "wrong-password-1").status_code == 401
    assert login(client, "no_such_user", "wrong-password-2").status_code == 401
    assert login(client, "shopper").status_code == 200

    entries = client.get("/transactions/admin/audit-log", headers=admin_headers).json()
    failed = [e for e in entries if e["action"] == "LOGIN_FAILED"]
    succeeded = [e for e in entries if e["action"] == "LOGIN_SUCCEEDED"]

    assert {e["detail"]["username"] for e in failed} == {"shopper", "no_such_user"}
    assert all(e["actor_username"] is None for e in failed)  # who typed it is unknown
    assert any(e["actor_username"] == "shopper" for e in succeeded)
    assert "wrong-password" not in json.dumps(entries)
    assert PASSWORD not in json.dumps(entries)


def test_audit_log_is_newest_first_and_records_admin_decisions(client):
    admin_headers, customer_id = setup_admin_and_customer(client)
    db = TestingSession()
    product = models.Product(name="Voucher", price_minor=999900, category="travel", stock=5)
    db.add(product)
    db.commit()
    held_id = add_transaction(db, customer_id, product.id, models.TransactionStatus.HELD_FOR_REVIEW, "h1")
    db.close()

    decision = client.post(f"/transactions/{held_id}/admin-decision?approve=false", headers=admin_headers)
    assert decision.status_code == 200, decision.text

    entries = client.get("/transactions/admin/audit-log", headers=admin_headers).json()
    newest = entries[0]
    assert newest["action"] == "ADMIN_REVIEW_DECISION"
    assert newest["actor_username"] == "boss"
    assert newest["target_id"] == held_id
    assert newest["detail"] == {"approved": False}
    ids = [e["id"] for e in entries]
    assert ids == sorted(ids, reverse=True)


def test_customers_cannot_see_summary_or_audit_log(client):
    setup_admin_and_customer(client)
    customer_headers = headers_for(client, "shopper")
    assert client.get("/transactions/admin/summary", headers=customer_headers).status_code == 403
    assert client.get("/transactions/admin/audit-log", headers=customer_headers).status_code == 403
