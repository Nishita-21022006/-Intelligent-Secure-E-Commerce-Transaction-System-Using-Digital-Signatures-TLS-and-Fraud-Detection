"""
crypto.py
Server-side RSA-PSS signature verification and canonical payload
serialization. Parameters here MUST match the client's Web Crypto API
configuration exactly: RSA-PSS, SHA-256, MGF1 with SHA-256, 32-byte salt.
"""

import base64
import json
import secrets

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

PSS_SALT_LENGTH = 32


def generate_nonce() -> str:
    """Cryptographically random, URL-safe nonce used for challenges and (later) transactions."""
    return secrets.token_urlsafe(32)


def canonical_json(payload: dict) -> bytes:
    """
    Deterministic JSON serialization: sorted keys, no extra whitespace,
    UTF-8 encoded. Both client and server must produce byte-identical
    output for the same logical payload, or signatures will never match.
    Used by the transaction-signing flow in a later phase.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_public_key(public_key_pem: str):
    return serialization.load_pem_public_key(public_key_pem.encode("utf-8"))


def verify_signature(public_key_pem: str, message: bytes, signature_b64: str) -> bool:
    """
    Verifies an RSA-PSS/SHA-256 signature over `message` using the given
    PEM-encoded public key. Returns True/False rather than raising, so
    callers can turn a failed verification into a clean rejection.
    """
    try:
        public_key = load_public_key(public_key_pem)
        signature = base64.b64decode(signature_b64)
        public_key.verify(
            signature,
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=PSS_SALT_LENGTH,
            ),
            hashes.SHA256(),
        )
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False