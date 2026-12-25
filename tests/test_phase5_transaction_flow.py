"""
test_phase5_transaction_flow.py
End-to-end test for the adaptive transaction flow: register, login,
generate + register an RSA key (simulating the browser's Web Crypto
flow using the `cryptography` library), submit a signed transaction,
and verify replay protection and amount-tampering are both rejected.
Also tests OTP verification and the admin manual-review endpoint, and
that the signed payload (format version 2) commits to its version and
key_id.

Uses an isolated in-memory SQLite database via FastAPI's
dependency_overrides, so this never touches your real data/app.db.
"""

import base64
import hashlib
import json
from datetime import datetime, timezone

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi.testclient import TestClient
from jose import jwt as jose_jwt
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database import Base, get_db
import models
from main import app

engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(bind=engine)
Base.metadata.create_all(bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


@pytest.fixture(scope="module")
def seeded_product():
    db = TestingSessionLocal()
    product = models.Product(name="Test Widget", description="test", price_minor=100000, category="electronics", stock=10)
    db.add(product)
    db.commit()
    db.refresh(product)
    db.close()
    return product.id


def _register_and_login(username):
    client.post("/auth/register", json={"username": username, "email": f"{username}@example.com", "password": "TestPass123"})
    resp = client.post("/auth/login", json={"username": username, "password": "TestPass123"})
    return resp.json()["access_token"]


def _generate_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return private_key, public_pem


def _sign(private_key, message: bytes) -> str:
    signature = private_key.sign(
        message,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
        hashes.SHA256(),
    )
    return base64.b64encode(signature).decode("utf-8")


def _register_key(token, private_key, public_pem):
    challenge_resp = client.get("/auth/keys/challenge", headers={"Authorization": f"Bearer {token}"})
    challenge = challenge_resp.json()
    signature_b64 = _sign(private_key, challenge["nonce"].encode("utf-8"))
    key_id = hashlib.sha256(public_pem.encode("utf-8")).hexdigest()

    resp = client.post(
        "/auth/keys/register",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "public_key_pem": public_pem,
            "key_id": key_id,
            "challenge_token": challenge["challenge_token"],
            "signature_b64": signature_b64,
        },
    )
    assert resp.status_code == 201, resp.text
    return key_id


def _canonical_json(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


PAYLOAD_VERSION = 2


def _submit_transaction(token, customer_id, product_id, amount, nonce, private_key, key_id, quantity=1):
    client_timestamp = datetime.now(timezone.utc)
    canonical_dict = {
        "payload_version": PAYLOAD_VERSION,
        "key_id": key_id,
        "customer_id": customer_id,
        "product_id": product_id,
        "amount": amount,
        "quantity": quantity,
        "timestamp": client_timestamp.isoformat(),
        "nonce": nonce,
    }
    signature_b64 = _sign(private_key, _canonical_json(canonical_dict))
    return client.post(
        "/transactions/",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "payload_version": PAYLOAD_VERSION,
            "customer_id": customer_id, "product_id": product_id, "amount": amount, "quantity": quantity,
            "client_timestamp": client_timestamp.isoformat(), "nonce": nonce,
            "key_id": key_id, "signature_b64": signature_b64,
        },
    )


def test_full_transaction_flow_and_replay_rejection(seeded_product):
    token = _register_and_login("carol")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    resp = _submit_transaction(token, customer_id, seeded_product, 100000, "integration-test-nonce-1", private_key, key_id)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    print(f"\nFirst transaction -> status: {body['status']}, risk_score: {body['risk_score']}, reasons: {body['reasons']}")
    assert body["status"] in ("APPROVED", "OTP_PENDING", "HELD_FOR_REVIEW")

    # --- Replay attack: resubmit with the exact same nonce ---
    replay_resp = _submit_transaction(token, customer_id, seeded_product, 100000, "integration-test-nonce-1", private_key, key_id)
    assert replay_resp.status_code == 400


def test_tampered_amount_rejected(seeded_product):
    token = _register_and_login("dave")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    client_timestamp = datetime.now(timezone.utc)
    canonical_dict = {
        "payload_version": PAYLOAD_VERSION, "key_id": key_id,
        "customer_id": customer_id, "product_id": seeded_product, "amount": 100000, "quantity": 1,
        "timestamp": client_timestamp.isoformat(), "nonce": "tamper-test-nonce-1",
    }
    signature_b64 = _sign(private_key, _canonical_json(canonical_dict))

    resp = client.post(
        "/transactions/",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "payload_version": PAYLOAD_VERSION,
            "customer_id": customer_id, "product_id": seeded_product, "amount": 500000, "quantity": 1,  # tampered
            "client_timestamp": client_timestamp.isoformat(), "nonce": "tamper-test-nonce-1",
            "key_id": key_id, "signature_b64": signature_b64,
        },
    )
    assert resp.status_code == 400


def test_quantity_multiplies_expected_amount(seeded_product):
    """A quantity of 2 must be priced at exactly 2x the catalog price."""
    token = _register_and_login("ivy")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    # Correct: 2 x 100000 = 200000
    resp = _submit_transaction(token, customer_id, seeded_product, 200000, "qty-test-nonce-1", private_key, key_id, quantity=2)
    assert resp.status_code == 201, resp.text

    # Incorrect: claims quantity 2 but amount matches only 1x price
    resp2 = _submit_transaction(token, customer_id, seeded_product, 100000, "qty-test-nonce-2", private_key, key_id, quantity=2)
    assert resp2.status_code == 400


def test_otp_verification_approves_transaction(seeded_product):
    token = _register_and_login("erin")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    resp = _submit_transaction(token, customer_id, seeded_product, 100000, "otp-test-nonce-1", private_key, key_id)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "OTP_PENDING", f"expected OTP_PENDING for a brand-new device, got {body}"
    assert body["otp_code"] is not None

    verify_resp = client.post(
        f"/transactions/{body['id']}/verify-otp",
        headers={"Authorization": f"Bearer {token}"},
        json={"code": body["otp_code"]},
    )
    assert verify_resp.status_code == 200, verify_resp.text
    assert verify_resp.json()["status"] == "APPROVED"


def test_otp_verification_rejects_wrong_code(seeded_product):
    token = _register_and_login("frank")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    resp = _submit_transaction(token, customer_id, seeded_product, 100000, "otp-test-nonce-2", private_key, key_id)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "OTP_PENDING"

    wrong_code = "000000" if body["otp_code"] != "000000" else "111111"
    verify_resp = client.post(
        f"/transactions/{body['id']}/verify-otp",
        headers={"Authorization": f"Bearer {token}"},
        json={"code": wrong_code},
    )
    assert verify_resp.status_code == 400


def test_admin_can_approve_held_for_review_transaction(seeded_product):
    customer_token = _register_and_login("grace")
    customer_id = int(jose_jwt.get_unverified_claims(customer_token)["sub"])

    admin_token = _register_and_login("admin_review_test")
    admin_id = int(jose_jwt.get_unverified_claims(admin_token)["sub"])

    db = TestingSessionLocal()
    admin_user = db.query(models.User).filter(models.User.id == admin_id).first()
    admin_user.role = models.UserRole.ADMIN
    db.commit()

    held_transaction = models.Transaction(
        customer_id=customer_id,
        product_id=seeded_product,
        amount_minor=100000,
        nonce="admin-review-test-nonce",
        client_timestamp=datetime.now(timezone.utc),
        signature_b64="placeholder-not-reverified-by-admin-endpoint",
        canonical_payload="{}",
        key_id="placeholder-key-id",
        status=models.TransactionStatus.HELD_FOR_REVIEW,
        risk_score=90,
    )
    db.add(held_transaction)
    db.commit()
    db.refresh(held_transaction)
    transaction_id = held_transaction.id
    db.close()

    customer_attempt = client.post(
        f"/transactions/{transaction_id}/admin-decision",
        params={"approve": True},
        headers={"Authorization": f"Bearer {customer_token}"},
    )
    assert customer_attempt.status_code == 403

    admin_resp = client.post(
        f"/transactions/{transaction_id}/admin-decision",
        params={"approve": True},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert admin_resp.status_code == 200, admin_resp.text
    assert admin_resp.json()["status"] == "APPROVED"


def test_admin_can_reject_held_for_review_transaction(seeded_product):
    customer_token = _register_and_login("henry")
    customer_id = int(jose_jwt.get_unverified_claims(customer_token)["sub"])

    db = TestingSessionLocal()
    admin_user = db.query(models.User).filter(models.User.username == "admin_review_test").first()
    assert admin_user is not None, "run after test_admin_can_approve_held_for_review_transaction"

    held_transaction = models.Transaction(
        customer_id=customer_id,
        product_id=seeded_product,
        amount_minor=999999,
        nonce="admin-review-test-nonce-2",
        client_timestamp=datetime.now(timezone.utc),
        signature_b64="placeholder-not-reverified-by-admin-endpoint",
        canonical_payload="{}",
        key_id="placeholder-key-id-2",
        status=models.TransactionStatus.HELD_FOR_REVIEW,
        risk_score=95,
    )
    db.add(held_transaction)
    db.commit()
    db.refresh(held_transaction)
    transaction_id = held_transaction.id
    db.close()

    admin_token = _register_and_login("admin_review_test")
    admin_resp = client.post(
        f"/transactions/{transaction_id}/admin-decision",
        params={"approve": False},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert admin_resp.status_code == 200, admin_resp.text
    assert admin_resp.json()["status"] == "REJECTED"


def _post_signed(token, signed_fields: dict, request_fields: dict, private_key):
    """Sign `signed_fields` but send `request_fields`, to simulate a mismatch."""
    signature_b64 = _sign(private_key, _canonical_json(signed_fields))
    return client.post(
        "/transactions/",
        headers={"Authorization": f"Bearer {token}"},
        json={**request_fields, "signature_b64": signature_b64},
    )


def _base_request(customer_id, product_id, key_id, nonce):
    return {
        "payload_version": PAYLOAD_VERSION, "customer_id": customer_id, "product_id": product_id,
        "amount": 100000, "quantity": 1, "client_timestamp": datetime.now(timezone.utc).isoformat(),
        "nonce": nonce, "key_id": key_id,
    }


def _signed_view(request: dict) -> dict:
    """The fields the server rebuilds and verifies (timestamp is signed as 'timestamp')."""
    return {
        "payload_version": request["payload_version"], "key_id": request["key_id"],
        "customer_id": request["customer_id"], "product_id": request["product_id"],
        "amount": request["amount"], "quantity": request["quantity"],
        "timestamp": request["client_timestamp"], "nonce": request["nonce"],
    }


def test_outdated_payload_version_is_rejected(seeded_product):
    """A client still using the old v1 format (no version or key_id signed) is refused."""
    token = _register_and_login("judy")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    request = _base_request(customer_id, seeded_product, key_id, "version-test-nonce-1")
    request["payload_version"] = 1
    old_format = {k: v for k, v in _signed_view(request).items() if k not in ("payload_version", "key_id")}

    resp = _post_signed(token, old_format, request, private_key)
    assert resp.status_code == 400
    assert "Unsupported signed payload version" in resp.json()["detail"]


def test_signature_must_cover_the_key_id(seeded_product):
    """Signing with one key_id inside the payload but sending another is rejected."""
    token = _register_and_login("kim")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    request = _base_request(customer_id, seeded_product, key_id, "keybind-test-nonce-1")
    signed = {**_signed_view(request), "key_id": "some-other-key-id"}

    resp = _post_signed(token, signed, request, private_key)
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Invalid signature"


def test_claiming_v2_while_signing_the_old_format_is_rejected(seeded_product):
    """Declaring version 2 doesn't help if the version and key_id weren't actually signed."""
    token = _register_and_login("leo")
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])

    request = _base_request(customer_id, seeded_product, key_id, "downgrade-test-nonce-1")
    old_format = {k: v for k, v in _signed_view(request).items() if k not in ("payload_version", "key_id")}

    resp = _post_signed(token, old_format, request, private_key)
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Invalid signature"


def _otp_pending_transaction(username, nonce, seeded_product):
    """Register a customer with a fresh key and place an order that needs an OTP."""
    token = _register_and_login(username)
    private_key, public_pem = _generate_keypair()
    key_id = _register_key(token, private_key, public_pem)
    customer_id = int(jose_jwt.get_unverified_claims(token)["sub"])
    resp = _submit_transaction(token, customer_id, seeded_product, 100000, nonce, private_key, key_id)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "OTP_PENDING", f"expected OTP_PENDING for a brand-new device, got {body}"
    return token, key_id, body


def test_correct_otp_cannot_approve_after_key_revoked(seeded_product):
    """Module 8: the policy is re-checked after the OTP. A key revoked in the meantime wins."""
    token, key_id, body = _otp_pending_transaction("mona", "otp-revoke-nonce-1", seeded_product)

    revoke = client.post(f"/auth/keys/{key_id}/revoke", headers={"Authorization": f"Bearer {token}"})
    assert revoke.status_code == 204, revoke.text

    verify = client.post(
        f"/transactions/{body['id']}/verify-otp",
        headers={"Authorization": f"Bearer {token}"},
        json={"code": body["otp_code"]},
    )
    assert verify.status_code == 200, verify.text
    assert verify.json()["status"] == "REJECTED"
    assert "revoked" in verify.json()["reasons"][0]


def test_correct_otp_cannot_approve_a_high_risk_transaction(seeded_product):
    """Module 8: OTP must not approve a high-risk transaction; it goes to admin review instead."""
    token, _, body = _otp_pending_transaction("ned", "otp-highrisk-nonce-1", seeded_product)

    # Simulate the stored risk now being high (e.g. a re-scored model): 0.90 >= 0.75.
    db = TestingSessionLocal()
    result = db.query(models.FraudResult).filter(models.FraudResult.transaction_id == body["id"]).first()
    result.ml_probability = 9000
    db.commit()
    db.close()

    verify = client.post(
        f"/transactions/{body['id']}/verify-otp",
        headers={"Authorization": f"Bearer {token}"},
        json={"code": body["otp_code"]},
    )
    assert verify.status_code == 200, verify.text
    assert verify.json()["status"] == "HELD_FOR_REVIEW"

