"""
auth_routes.py
Registration, login, and RSA public-key registration with
proof-of-possession. Login is rate-limited per client IP to slow
down password brute-force attempts, and every login attempt
(successful or failed) is written to the audit log.
"""

import json
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

import crypto
import models
import schemas
from auth import create_access_token, decode_token, get_current_user, hash_password, verify_password
from database import get_db
from rate_limiter import limiter

router = APIRouter(prefix="/auth", tags=["auth"])

CHALLENGE_EXPIRE_SECONDS = 120
LOGIN_RATE_LIMIT = "5/minute"


@router.post("/register", response_model=schemas.UserOut, status_code=status.HTTP_201_CREATED)
def register(payload: schemas.UserCreate, db: Session = Depends(get_db)):
    existing = (
        db.query(models.User)
        .filter((models.User.username == payload.username) | (models.User.email == payload.email))
        .first()
    )
    if existing:
        raise HTTPException(status_code=400, detail="Username or email already registered")

    user = models.User(
        username=payload.username,
        email=payload.email,
        password_hash=hash_password(payload.password),
        role=models.UserRole.CUSTOMER,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.post("/login", response_model=schemas.Token)
@limiter.limit(LOGIN_RATE_LIMIT)
def login(request: Request, payload: schemas.LoginRequest, db: Session = Depends(get_db)):
    # `request` is required by SlowAPI to identify the caller's IP address.
    user = db.query(models.User).filter(models.User.username == payload.username).first()
    client_ip = request.client.host if request.client else None

    if user is None or not verify_password(payload.password, user.password_hash):
        # Record the attempt. The attempted username is stored (truncated) so
        # repeated guessing against one account is visible; the password never is.
        # The actor is unknown: whoever typed the wrong password may not be
        # the account owner, so the account is recorded as the target instead.
        db.add(models.AuditLog(
            actor_user_id=None,
            action="LOGIN_FAILED",
            target_type="users",
            target_id=user.id if user else None,
            detail_json=json.dumps({"username": payload.username[:64], "ip": client_ip}),
        ))
        db.commit()
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    db.add(models.AuditLog(
        actor_user_id=user.id,
        action="LOGIN_SUCCEEDED",
        target_type="users",
        target_id=user.id,
        detail_json=json.dumps({"role": user.role.value, "ip": client_ip}),
    ))
    db.commit()

    token = create_access_token({"sub": str(user.id), "role": user.role.value})
    return schemas.Token(access_token=token)


@router.get("/keys/challenge", response_model=schemas.KeyChallengeOut)
def get_key_challenge(current_user: models.User = Depends(get_current_user)):
    nonce = crypto.generate_nonce()
    challenge_token = create_access_token(
        {"sub": str(current_user.id), "nonce": nonce, "type": "key_challenge"},
        expires_delta=timedelta(seconds=CHALLENGE_EXPIRE_SECONDS),
    )
    return schemas.KeyChallengeOut(
        challenge_token=challenge_token,
        nonce=nonce,
        expires_in_seconds=CHALLENGE_EXPIRE_SECONDS,
    )


@router.post("/keys/register", response_model=schemas.CustomerKeyOut, status_code=status.HTTP_201_CREATED)
def register_key(
    payload: schemas.KeyRegisterRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    challenge_payload = decode_token(payload.challenge_token)
    if challenge_payload.get("type") != "key_challenge":
        raise HTTPException(status_code=400, detail="Invalid challenge token")
    if str(challenge_payload.get("sub")) != str(current_user.id):
        raise HTTPException(status_code=403, detail="Challenge does not belong to this user")

    nonce = challenge_payload.get("nonce")
    if not nonce:
        raise HTTPException(status_code=400, detail="Invalid challenge token")

    if not crypto.verify_signature(payload.public_key_pem, nonce.encode("utf-8"), payload.signature_b64):
        raise HTTPException(status_code=400, detail="Proof-of-possession signature invalid")

    existing_key = db.query(models.CustomerKey).filter(models.CustomerKey.key_id == payload.key_id).first()
    if existing_key:
        raise HTTPException(status_code=400, detail="This key_id is already registered")

    # Revoke any previously active key for this user: one active signing
    # key per customer at a time (rotation via re-registration).
    db.query(models.CustomerKey).filter(
        models.CustomerKey.user_id == current_user.id,
        models.CustomerKey.status == models.KeyStatus.ACTIVE,
    ).update({"status": models.KeyStatus.REVOKED, "revoked_at": datetime.now(timezone.utc)})

    new_key = models.CustomerKey(
        user_id=current_user.id,
        key_id=payload.key_id,
        public_key_pem=payload.public_key_pem,
        status=models.KeyStatus.ACTIVE,
    )
    db.add(new_key)
    db.add(models.AuditLog(
        actor_user_id=current_user.id,
        action="KEY_REGISTERED",
        target_type="customer_keys",
        detail_json=f'{{"key_id": "{payload.key_id}"}}',
    ))
    db.commit()
    db.refresh(new_key)
    return new_key


@router.post("/keys/{key_id}/revoke", status_code=status.HTTP_204_NO_CONTENT)
def revoke_key(key_id: str, current_user: models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    key = (
        db.query(models.CustomerKey)
        .filter(models.CustomerKey.key_id == key_id, models.CustomerKey.user_id == current_user.id)
        .first()
    )
    if key is None:
        raise HTTPException(status_code=404, detail="Key not found")

    key.status = models.KeyStatus.REVOKED
    key.revoked_at = datetime.now(timezone.utc)
    db.add(models.AuditLog(
        actor_user_id=current_user.id,
        action="KEY_REVOKED",
        target_type="customer_keys",
        target_id=key.id,
        detail_json=f'{{"key_id": "{key_id}"}}',
    ))
    db.commit()
    return None
