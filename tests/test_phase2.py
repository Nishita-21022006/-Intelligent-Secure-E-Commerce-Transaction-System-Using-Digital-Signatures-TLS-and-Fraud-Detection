import base64

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

import auth
import crypto
import replay_protection


def test_password_hash_roundtrip():
    hashed = auth.hash_password("correct horse battery staple")
    assert auth.verify_password("correct horse battery staple", hashed)
    assert not auth.verify_password("wrong password", hashed)


def test_jwt_roundtrip():
    token = auth.create_access_token({"sub": "42"})
    payload = auth.decode_token(token)
    assert payload["sub"] == "42"
    assert payload["type"] == "access"


def test_timestamp_validation():
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    assert replay_protection.validate_timestamp(now) is True
    assert replay_protection.validate_timestamp(now - timedelta(seconds=300)) is False


def _generate_test_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return private_key, public_pem


def _sign(private_key, message: bytes) -> str:
    signature = private_key.sign(
        message,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=crypto.PSS_SALT_LENGTH),
        hashes.SHA256(),
    )
    return base64.b64encode(signature).decode("utf-8")


def test_signature_verification_accepts_valid_signature():
    private_key, public_pem = _generate_test_keypair()
    message = b"hello world"
    assert crypto.verify_signature(public_pem, message, _sign(private_key, message)) is True


def test_signature_verification_rejects_tampered_message():
    private_key, public_pem = _generate_test_keypair()
    signature_b64 = _sign(private_key, b"original message")
    assert crypto.verify_signature(public_pem, b"tampered message", signature_b64) is False


def test_signature_verification_rejects_wrong_key():
    _, public_pem_a = _generate_test_keypair()
    private_key_b, _ = _generate_test_keypair()
    message = b"hello world"
    assert crypto.verify_signature(public_pem_a, message, _sign(private_key_b, message)) is False