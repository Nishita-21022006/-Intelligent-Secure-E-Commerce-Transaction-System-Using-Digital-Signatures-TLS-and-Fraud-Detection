from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
import models
import replay_protection


def test_nonce_reuse_is_rejected():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()

    user = models.User(username="t1", email="t1@example.com", password_hash="x")
    db.add(user)
    db.commit()
    db.refresh(user)

    assert replay_protection.check_and_record_nonce(db, user.id, "nonce-1") is True
    assert replay_protection.check_and_record_nonce(db, user.id, "nonce-1") is False
    assert replay_protection.check_and_record_nonce(db, user.id, "nonce-2") is True

    db.close()