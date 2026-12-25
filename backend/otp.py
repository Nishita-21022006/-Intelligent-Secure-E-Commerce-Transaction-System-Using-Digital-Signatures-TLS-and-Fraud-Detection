"""
otp.py
Simulated OTP generation and verification. This is an academic prototype
— there is no real SMS/email provider; the OTP code is returned directly
in the API response, as agreed for this project's scope.
"""

import hashlib
import random

OTP_LENGTH = 6
OTP_EXPIRE_SECONDS = 300  # 5 minutes
MAX_OTP_ATTEMPTS = 3


def generate_otp() -> str:
    return "".join(str(random.randint(0, 9)) for _ in range(OTP_LENGTH))


def hash_otp(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def verify_otp_code(code: str, code_hash: str) -> bool:
    return hash_otp(code) == code_hash