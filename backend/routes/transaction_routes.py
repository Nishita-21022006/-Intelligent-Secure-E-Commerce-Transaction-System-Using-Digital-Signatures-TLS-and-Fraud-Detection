"""
transaction_routes.py
The adaptive security decision engine's entry point: verifies the
signed transaction, checks replay protection, scores fraud risk with
the hybrid rule-based + ML system, explains the ML score with SHAP, and
decides the outcome. Also handles OTP verification, admin manual review,
transaction history, and admin dashboard views (summary counts and the
audit log).
"""

import json
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

import crypto
import fraud_rules
import models
import otp
import replay_protection
import risk_engine
import schemas
from auth import get_current_user, require_admin
from database import get_db

router = APIRouter(prefix="/transactions", tags=["transactions"])

# Signed payload format. v2 adds payload_version and key_id to the signed
# fields, so the signature also commits to which key authorised the
# transaction and which format it was signed in. Only the current version
# is accepted: an older, weaker format can't be replayed as a downgrade.
PAYLOAD_VERSION = 2

GLOBAL_FALLBACK_MEAN_RUPEES = 1500.0
GLOBAL_FALLBACK_STD_RUPEES = 800.0


def _log(db: Session, actor_user_id, action: str, target_type=None, target_id=None, detail: dict | None = None):
    db.add(models.AuditLog(
        actor_user_id=actor_user_id, action=action, target_type=target_type,
        target_id=target_id, detail_json=json.dumps(detail or {}),
    ))
    db.commit()


def _parse_client_timestamp(raw: str) -> datetime:
    """
    Parses the client's timestamp string for internal use (replay checks,
    feature engineering, storage). Note: this parsed datetime is NEVER
    used to rebuild the canonical signing payload -- that must use the
    exact original string, since Python's datetime.isoformat() does not
    byte-for-byte match JavaScript's Date.toISOString() (different
    fractional-second precision and UTC suffix), which would otherwise
    break signature verification for any real browser client.
    """
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid timestamp format")


def _extract_quantity(canonical_payload: str) -> int:
    try:
        return json.loads(canonical_payload).get("quantity", 1)
    except (json.JSONDecodeError, AttributeError, TypeError):
        return 1


def _fraud_details(transaction: models.Transaction) -> tuple[list[str], list[dict]]:
    """
    Rule reasons and SHAP factors stored for a transaction.
    Rows saved before SHAP was added hold a plain JSON list of rule
    reasons; newer rows hold {"rule_reasons": [...], "shap_top_factors": [...]}.
    """
    result = transaction.fraud_result
    if result is None or not result.shap_explanation_json:
        return [], []
    try:
        data = json.loads(result.shap_explanation_json)
    except json.JSONDecodeError:
        return [], []
    if isinstance(data, list):
        return [str(r) for r in data], []
    return data.get("rule_reasons", []), data.get("shap_top_factors", [])


def _admin_out(t: models.Transaction) -> schemas.AdminTransactionOut:
    reasons, explanation = _fraud_details(t)
    return schemas.AdminTransactionOut(
        id=t.id,
        customer_username=t.customer.username if t.customer else "Unknown",
        product_name=t.product.name if t.product else "Unknown",
        quantity=_extract_quantity(t.canonical_payload),
        amount_minor=t.amount_minor,
        status=t.status.value,
        risk_score=t.risk_score,
        created_at=t.created_at,
        reasons=reasons,
        explanation=explanation,
    )


def compute_live_features(db: Session, customer_id: int, key_id: str, client_timestamp: datetime, amount_rupees: float) -> dict:
    prior = (
        db.query(models.Transaction)
        .filter(models.Transaction.customer_id == customer_id)
        .filter(models.Transaction.client_timestamp < client_timestamp)
        .order_by(models.Transaction.client_timestamp.asc())
        .all()
    )

    # SQLite does not preserve timezone info: a timestamp read back out of
    # the database comes back as timezone-naive even though it was stored
    # as UTC. client_timestamp (the current request) is always timezone-
    # aware, so comparing it directly against raw DB values throws
    # "can't compare offset-naive and offset-aware datetimes" the moment
    # a customer has at least one prior transaction. Normalize here rather
    # than mutate the ORM objects (which would mark them dirty).
    prior_timestamps = [
        t.client_timestamp if t.client_timestamp.tzinfo else t.client_timestamp.replace(tzinfo=timezone.utc)
        for t in prior
    ]

    amounts = [t.amount_minor / 100.0 for t in prior]
    if amounts:
        cust_avg = sum(amounts) / len(amounts)
        variance = sum((a - cust_avg) ** 2 for a in amounts) / len(amounts)
        cust_std = variance ** 0.5
    else:
        cust_avg = GLOBAL_FALLBACK_MEAN_RUPEES
        cust_std = GLOBAL_FALLBACK_STD_RUPEES

    amount_deviation = (amount_rupees - cust_avg) / (cust_std + 1e-6)

    window_start = client_timestamp - timedelta(hours=1)
    tx_count_last_1h = sum(1 for ts in prior_timestamps if window_start <= ts < client_timestamp)

    time_since_last_tx_seconds = (
        (client_timestamp - prior_timestamps[-1]).total_seconds() if prior_timestamps else -1
    )

    seen_keys = {t.key_id for t in prior}
    is_new_device = 0 if key_id in seen_keys else 1

    # Hour and weekday in the store's local time, matching the training data
    # (see risk_engine.STORE_TIMEZONE). Time differences above stay in UTC.
    local_time = risk_engine.to_store_time(client_timestamp)

    return {
        "hour_of_day": local_time.hour,
        "day_of_week": local_time.weekday(),
        "customer_historical_tx_count": len(prior),
        "customer_avg_amount": cust_avg,
        "customer_std_amount": cust_std,
        "amount_deviation": amount_deviation,
        "time_since_last_tx_seconds": time_since_last_tx_seconds,
        "tx_count_last_1h": tx_count_last_1h,
        "is_new_device": is_new_device,
        "amount": amount_rupees,
    }


@router.post("/", response_model=schemas.TransactionOut, status_code=status.HTTP_201_CREATED)
def create_transaction(
    payload: schemas.TransactionCreate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.customer_id != current_user.id:
        raise HTTPException(status_code=403, detail="Cannot submit a transaction for another customer")

    if payload.payload_version != PAYLOAD_VERSION:
        _log(db, current_user.id, "TRANSACTION_REJECTED",
             detail={"reason": f"unsupported payload version {payload.payload_version}"})
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported signed payload version {payload.payload_version}. "
                   "Reload the page to get the current version of the store.",
        )

    product = db.query(models.Product).filter(models.Product.id == payload.product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")

    parsed_timestamp = _parse_client_timestamp(payload.client_timestamp)

    if not replay_protection.validate_timestamp(parsed_timestamp):
        _log(db, current_user.id, "TRANSACTION_REJECTED", detail={"reason": "timestamp outside acceptable window"})
        raise HTTPException(status_code=400, detail="Transaction timestamp rejected (expired or clock drift too large)")

    if not replay_protection.check_and_record_nonce(db, current_user.id, payload.nonce):
        _log(db, current_user.id, "TRANSACTION_REJECTED", detail={"reason": "nonce reuse (replay attempt)"})
        raise HTTPException(status_code=400, detail="Duplicate transaction detected (nonce already used)")

    key = (
        db.query(models.CustomerKey)
        .filter(models.CustomerKey.key_id == payload.key_id, models.CustomerKey.user_id == current_user.id)
        .first()
    )
    if key is None:
        raise HTTPException(status_code=400, detail="Unknown signing key")
    if key.status != models.KeyStatus.ACTIVE:
        _log(db, current_user.id, "TRANSACTION_REJECTED", detail={"reason": "revoked key used"})
        raise HTTPException(status_code=400, detail="Signing key has been revoked")

    # IMPORTANT: use payload.client_timestamp (the raw string) here, not
    # parsed_timestamp.isoformat() -- it must byte-for-byte match whatever
    # string the client actually signed.
    canonical_dict = {
        "payload_version": payload.payload_version,
        "key_id": payload.key_id,
        "customer_id": payload.customer_id,
        "product_id": payload.product_id,
        "amount": payload.amount,
        "quantity": payload.quantity,
        "timestamp": payload.client_timestamp,
        "nonce": payload.nonce,
    }
    message = crypto.canonical_json(canonical_dict)

    if not crypto.verify_signature(key.public_key_pem, message, payload.signature_b64):
        _log(db, current_user.id, "TRANSACTION_REJECTED", detail={"reason": "invalid signature"})
        raise HTTPException(status_code=400, detail="Invalid signature")

    expected_amount = product.price_minor * payload.quantity
    if payload.amount != expected_amount:
        _log(db, current_user.id, "TRANSACTION_REJECTED", detail={"reason": "amount does not match catalog price * quantity"})
        raise HTTPException(status_code=400, detail="Transaction amount does not match product price")

    amount_rupees = payload.amount / 100.0
    features = compute_live_features(db, current_user.id, payload.key_id, parsed_timestamp, amount_rupees)

    rule_result = fraud_rules.evaluate_rules(
        amount=amount_rupees,
        customer_avg_amount=features["customer_avg_amount"],
        hour_of_day=features["hour_of_day"],
        is_new_device=bool(features["is_new_device"]),
        tx_count_last_1h=features["tx_count_last_1h"],
    )

    raw_features = {**features, "product_category": product.category}
    ml_probability = risk_engine.score_transaction(raw_features)
    risk_level = risk_engine.classify_risk(ml_probability, rule_result.flagged)

    # Module 7: why the ML model gave this score (top SHAP factors).
    # Returns [] if SHAP is unavailable; the decision never depends on it.
    explanation = risk_engine.explain_transaction(raw_features)

    if risk_level == "LOW":
        status_value = models.TransactionStatus.APPROVED
    elif risk_level == "MEDIUM":
        status_value = models.TransactionStatus.OTP_PENDING
    else:
        status_value = models.TransactionStatus.HELD_FOR_REVIEW

    transaction = models.Transaction(
        customer_id=current_user.id,
        product_id=product.id,
        amount_minor=payload.amount,
        nonce=payload.nonce,
        client_timestamp=parsed_timestamp,
        signature_b64=payload.signature_b64,
        canonical_payload=message.decode("utf-8"),
        key_id=payload.key_id,
        status=status_value,
        risk_score=int(ml_probability * 100),
    )
    db.add(transaction)
    db.commit()
    db.refresh(transaction)

    db.add(models.FraudResult(
        transaction_id=transaction.id,
        rule_based_flag=rule_result.flagged,
        ml_probability=int(ml_probability * 10000),
        model_version=risk_engine.METADATA.get("model_version", "v1"),
        shap_explanation_json=json.dumps({
            "rule_reasons": rule_result.reasons,
            "shap_top_factors": explanation,
        }),
    ))
    _log(db, current_user.id, "TRANSACTION_SUBMITTED", "transactions", transaction.id,
         {"risk_level": risk_level, "ml_probability": ml_probability})

    otp_code = None
    if status_value == models.TransactionStatus.OTP_PENDING:
        otp_code = otp.generate_otp()
        db.add(models.OtpChallenge(
            transaction_id=transaction.id,
            otp_code_hash=otp.hash_otp(otp_code),
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=otp.OTP_EXPIRE_SECONDS),
        ))
        db.commit()

    return schemas.TransactionOut(
        id=transaction.id, status=transaction.status.value, risk_score=transaction.risk_score,
        reasons=rule_result.reasons, explanation=explanation, otp_code=otp_code,
    )


@router.get("/", response_model=list[schemas.TransactionHistoryOut])
def list_my_transactions(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    transactions = (
        db.query(models.Transaction)
        .filter(models.Transaction.customer_id == current_user.id)
        .order_by(models.Transaction.created_at.desc())
        .all()
    )
    return [
        schemas.TransactionHistoryOut(
            id=t.id,
            product_name=t.product.name if t.product else "Unknown",
            quantity=_extract_quantity(t.canonical_payload),
            amount_minor=t.amount_minor,
            status=t.status.value,
            risk_score=t.risk_score,
            created_at=t.created_at,
        )
        for t in transactions
    ]


@router.get("/admin/held-for-review", response_model=list[schemas.AdminTransactionOut])
def list_held_for_review(
    admin_user: models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    transactions = (
        db.query(models.Transaction)
        .filter(models.Transaction.status == models.TransactionStatus.HELD_FOR_REVIEW)
        .order_by(models.Transaction.created_at.asc())
        .all()
    )
    return [_admin_out(t) for t in transactions]


@router.get("/admin/recent", response_model=list[schemas.AdminTransactionOut])
def list_recent_transactions(
    admin_user: models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    transactions = (
        db.query(models.Transaction)
        .order_by(models.Transaction.created_at.desc())
        .limit(20)
        .all()
    )
    return [_admin_out(t) for t in transactions]


@router.get("/admin/summary", response_model=schemas.AdminSummaryOut)
def admin_summary(
    admin_user: models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """All-time counts for the dashboard (Module 9)."""
    counts = dict(
        db.query(models.Transaction.status, func.count(models.Transaction.id))
        .group_by(models.Transaction.status)
        .all()
    )
    S = models.TransactionStatus

    # Suspicious = a fraud rule fired, or the model's probability (stored
    # x10000) reached the decision threshold, whatever the final outcome.
    threshold = int(risk_engine.DECISION_THRESHOLD * 10000)
    suspicious = (
        db.query(func.count(models.FraudResult.id))
        .filter(or_(models.FraudResult.rule_based_flag.is_(True), models.FraudResult.ml_probability >= threshold))
        .scalar()
    )
    blocked = (
        db.query(func.count(models.AuditLog.id))
        .filter(models.AuditLog.action == "TRANSACTION_REJECTED")
        .scalar()
    )

    return schemas.AdminSummaryOut(
        total_transactions=sum(counts.values()),
        approved=counts.get(S.APPROVED, 0) + counts.get(S.OTP_VERIFIED, 0),
        otp_pending=counts.get(S.OTP_PENDING, 0),
        held_for_review=counts.get(S.HELD_FOR_REVIEW, 0),
        rejected=counts.get(S.REJECTED, 0),
        expired=counts.get(S.EXPIRED, 0),
        suspicious=suspicious or 0,
        blocked_attempts=blocked or 0,
    )


@router.get("/admin/audit-log", response_model=list[schemas.AuditLogOut])
def list_audit_log(
    limit: int = Query(100, ge=1, le=500),
    admin_user: models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Most recent audit log entries, newest first, with actor usernames."""
    rows = (
        db.query(models.AuditLog)
        .order_by(models.AuditLog.created_at.desc(), models.AuditLog.id.desc())
        .limit(limit)
        .all()
    )
    actor_ids = {r.actor_user_id for r in rows if r.actor_user_id is not None}
    usernames = dict(
        db.query(models.User.id, models.User.username).filter(models.User.id.in_(actor_ids)).all()
    ) if actor_ids else {}

    def parse(detail_json):
        try:
            value = json.loads(detail_json) if detail_json else {}
            return value if isinstance(value, dict) else {"value": value}
        except json.JSONDecodeError:
            return {"raw": detail_json}

    return [
        schemas.AuditLogOut(
            id=r.id,
            created_at=r.created_at,
            actor_username=usernames.get(r.actor_user_id),
            action=r.action,
            target_type=r.target_type,
            target_id=r.target_id,
            detail=parse(r.detail_json),
        )
        for r in rows
    ]


@router.post("/{transaction_id}/verify-otp", response_model=schemas.TransactionOut)
def verify_otp_endpoint(
    transaction_id: int,
    payload: schemas.OtpVerifyRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    transaction = (
        db.query(models.Transaction)
        .filter(models.Transaction.id == transaction_id, models.Transaction.customer_id == current_user.id)
        .first()
    )
    if transaction is None:
        raise HTTPException(status_code=404, detail="Transaction not found")
    if transaction.status != models.TransactionStatus.OTP_PENDING:
        raise HTTPException(status_code=400, detail="Transaction is not awaiting OTP verification")

    challenge = transaction.otp_challenge
    if challenge is None:
        raise HTTPException(status_code=400, detail="No OTP challenge found for this transaction")

    if datetime.now(timezone.utc) > challenge.expires_at.replace(tzinfo=timezone.utc):
        transaction.status = models.TransactionStatus.EXPIRED
        db.commit()
        raise HTTPException(status_code=400, detail="OTP has expired")

    if challenge.attempts >= otp.MAX_OTP_ATTEMPTS:
        transaction.status = models.TransactionStatus.REJECTED
        db.commit()
        raise HTTPException(status_code=400, detail="Maximum OTP attempts exceeded")

    challenge.attempts += 1

    if not otp.verify_otp_code(payload.code, challenge.otp_code_hash):
        db.commit()
        raise HTTPException(status_code=400, detail="Incorrect OTP code")

    challenge.verified = True
    transaction.status = models.TransactionStatus.OTP_VERIFIED
    db.commit()
    _log(db, current_user.id, "OTP_VERIFIED", "transactions", transaction.id)

    # The OTP proves the customer is present; it does not override the
    # security policy. Re-evaluate before approving, so a correct code can
    # never approve a transaction that is no longer eligible.
    final_status, reason = _reevaluate_after_otp(db, transaction)
    transaction.status = final_status
    db.commit()
    db.refresh(transaction)

    if final_status == models.TransactionStatus.APPROVED:
        _log(db, current_user.id, "TRANSACTION_APPROVED_AFTER_OTP", "transactions", transaction.id)
        reasons = []
    else:
        _log(db, current_user.id, "OTP_DECISION_OVERRIDDEN", "transactions", transaction.id,
             {"new_status": final_status.value, "reason": reason})
        reasons = [reason]

    return schemas.TransactionOut(id=transaction.id, status=transaction.status.value,
                                  risk_score=transaction.risk_score, reasons=reasons, otp_code=None)


def _reevaluate_after_otp(db: Session, transaction: models.Transaction):
    """
    Policy check after a correct OTP (Module 8). Returns (status, reason):
      - signing key revoked since the order was signed -> REJECTED
      - stored scores now classify as HIGH risk         -> HELD_FOR_REVIEW
      - otherwise                                       -> APPROVED
    """
    key = (
        db.query(models.CustomerKey)
        .filter(models.CustomerKey.key_id == transaction.key_id,
                models.CustomerKey.user_id == transaction.customer_id)
        .first()
    )
    if key is None or key.status != models.KeyStatus.ACTIVE:
        return models.TransactionStatus.REJECTED, "The signing key was revoked after this order was signed"

    result = transaction.fraud_result
    if result is not None and result.ml_probability is not None:
        risk_level = risk_engine.classify_risk(result.ml_probability / 10000, bool(result.rule_based_flag))
        if risk_level == "HIGH":
            return (models.TransactionStatus.HELD_FOR_REVIEW,
                    "Risk is high enough to need an administrator's review, even with the code")

    return models.TransactionStatus.APPROVED, None


@router.post("/{transaction_id}/admin-decision", response_model=schemas.TransactionOut)
def admin_decision(
    transaction_id: int,
    approve: bool,
    admin_user: models.User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    transaction = db.query(models.Transaction).filter(models.Transaction.id == transaction_id).first()
    if transaction is None:
        raise HTTPException(status_code=404, detail="Transaction not found")
    if transaction.status != models.TransactionStatus.HELD_FOR_REVIEW:
        raise HTTPException(status_code=400, detail="Transaction is not awaiting manual review")

    transaction.status = models.TransactionStatus.APPROVED if approve else models.TransactionStatus.REJECTED
    db.commit()
    db.refresh(transaction)

    _log(db, admin_user.id, "ADMIN_REVIEW_DECISION", "transactions", transaction.id, {"approved": approve})

    return schemas.TransactionOut(id=transaction.id, status=transaction.status.value, risk_score=transaction.risk_score, reasons=[], otp_code=None)
