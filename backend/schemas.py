"""
schemas.py
Pydantic models for request/response validation across the API.
"""

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


# ---------- Auth ----------

class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    id: int
    username: str
    email: EmailStr
    role: str
    created_at: datetime

    class Config:
        from_attributes = True


class LoginRequest(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ---------- Key management ----------

class KeyChallengeOut(BaseModel):
    challenge_token: str
    nonce: str
    expires_in_seconds: int


class KeyRegisterRequest(BaseModel):
    public_key_pem: str
    key_id: str
    challenge_token: str
    signature_b64: str


class CustomerKeyOut(BaseModel):
    key_id: str
    status: str
    created_at: datetime

    class Config:
        from_attributes = True
# ---------- Products ----------

class ProductOut(BaseModel):
    id: int
    name: str
    description: str | None = None
    price_minor: int
    category: str
    stock: int

    class Config:
        from_attributes = True


# ---------- Transactions ----------

class TransactionCreate(BaseModel):
    # Version of the signed payload format. Version 2 signs payload_version
    # and key_id too. Defaults to 1 so an outdated client gets a clear
    # "unsupported version" error instead of a validation error.
    payload_version: int = 1
    customer_id: int
    product_id: int
    amount: int  # paise; must equal product.price_minor * quantity exactly
    quantity: int = 1
    client_timestamp: str
    nonce: str
    key_id: str
    signature_b64: str


class ShapFactor(BaseModel):
    """One SHAP factor behind a fraud score (see risk_engine.explain_transaction)."""
    feature: str
    label: str           # plain-language description using the transaction's real values
    direction: str       # "raises_risk" or "lowers_risk"
    strength: str        # "strong", "moderate" or "slight", relative to the top factor
    shap_value: float    # raw SHAP value; not a percentage of the fraud probability


class TransactionOut(BaseModel):
    id: int
    status: str
    risk_score: int | None = None
    reasons: list[str] = []              # fraud rules that fired
    explanation: list[ShapFactor] = []   # top SHAP factors from the ML model
    otp_code: str | None = None  # simulated OTP shown directly (academic prototype only)


class OtpVerifyRequest(BaseModel):
    code: str
# ---------- Transaction history / admin views ----------

class TransactionHistoryOut(BaseModel):
    id: int
    product_name: str
    quantity: int
    amount_minor: int
    status: str
    risk_score: int | None = None
    created_at: datetime


class AdminTransactionOut(BaseModel):
    id: int
    customer_username: str
    product_name: str
    quantity: int
    amount_minor: int
    status: str
    risk_score: int | None = None
    created_at: datetime
    reasons: list[str] = []
    explanation: list[ShapFactor] = []


class AdminSummaryOut(BaseModel):
    """All-time counts for the admin dashboard."""
    total_transactions: int
    approved: int
    otp_pending: int
    held_for_review: int
    rejected: int
    expired: int
    suspicious: int          # flagged by a fraud rule or scored at/above the model's decision threshold
    blocked_attempts: int    # requests rejected before becoming transactions (bad signature, replay, revoked key...)


class AuditLogOut(BaseModel):
    id: int
    created_at: datetime
    actor_username: str | None = None
    action: str
    target_type: str | None = None
    target_id: int | None = None
    detail: dict = {}

