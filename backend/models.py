"""
models.py
SQLAlchemy ORM models for all 8 tables in the system.

Design notes:
- Monetary amounts are stored as integers in minor units (paise),
  never as floating-point, to avoid rounding errors.
- Every table has a created_at timestamp for audit purposes.
- Foreign keys enforce referential integrity between related tables.
"""

import enum
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from database import Base


class UserRole(str, enum.Enum):
    CUSTOMER = "customer"
    ADMIN = "admin"


class KeyStatus(str, enum.Enum):
    ACTIVE = "active"
    REVOKED = "revoked"


class TransactionStatus(str, enum.Enum):
    PENDING = "PENDING"
    OTP_PENDING = "OTP_PENDING"
    OTP_VERIFIED = "OTP_VERIFIED"
    APPROVED = "APPROVED"
    HELD_FOR_REVIEW = "HELD_FOR_REVIEW"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(128), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(Enum(UserRole), nullable=False, default=UserRole.CUSTOMER)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    keys = relationship("CustomerKey", back_populates="user")
    transactions = relationship("Transaction", back_populates="customer")


class CustomerKey(Base):
    __tablename__ = "customer_keys"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    key_id = Column(String(64), unique=True, nullable=False, index=True)
    public_key_pem = Column(Text, nullable=False)
    status = Column(Enum(KeyStatus), nullable=False, default=KeyStatus.ACTIVE)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    revoked_at = Column(DateTime, nullable=True)

    user = relationship("User", back_populates="keys")


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False)
    description = Column(Text, nullable=True)
    price_minor = Column(Integer, nullable=False)  # paise
    category = Column(String(32), nullable=False, default="electronics")
    stock = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False, index=True)
    amount_minor = Column(Integer, nullable=False)  # paise
    nonce = Column(String(64), nullable=False, index=True)
    client_timestamp = Column(DateTime, nullable=False)
    signature_b64 = Column(Text, nullable=False)
    canonical_payload = Column(Text, nullable=False)
    key_id = Column(String(64), nullable=False)
    status = Column(Enum(TransactionStatus), nullable=False, default=TransactionStatus.PENDING)
    risk_score = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    customer = relationship("User", back_populates="transactions")
    product = relationship("Product")
    otp_challenge = relationship("OtpChallenge", back_populates="transaction", uselist=False)
    fraud_result = relationship("FraudResult", back_populates="transaction", uselist=False)

    __table_args__ = (
        UniqueConstraint("customer_id", "nonce", name="uq_customer_nonce"),
    )


class Nonce(Base):
    __tablename__ = "nonces"

    id = Column(Integer, primary_key=True, index=True)
    nonce = Column(String(64), unique=True, nullable=False, index=True)
    customer_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    used_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class OtpChallenge(Base):
    __tablename__ = "otp_challenges"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), unique=True, nullable=False)
    otp_code_hash = Column(String(255), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    verified = Column(Boolean, default=False, nullable=False)
    attempts = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    transaction = relationship("Transaction", back_populates="otp_challenge")


class FraudResult(Base):
    __tablename__ = "fraud_results"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), unique=True, nullable=False)
    rule_based_flag = Column(Boolean, default=False, nullable=False)
    ml_probability = Column(Integer, nullable=True)
    model_version = Column(String(32), nullable=True)
    shap_explanation_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    transaction = relationship("Transaction", back_populates="fraud_result")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    actor_user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    action = Column(String(64), nullable=False)
    target_type = Column(String(64), nullable=True)
    target_id = Column(Integer, nullable=True)
    detail_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)