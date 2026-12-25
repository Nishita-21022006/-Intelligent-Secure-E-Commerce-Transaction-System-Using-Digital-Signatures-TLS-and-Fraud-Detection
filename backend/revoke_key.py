"""
revoke_key.py
Revokes (or restores) a customer signing key by its key_id.
Used for Phase 7 attack scenario #6: a transaction signed with a
revoked key must be rejected by the server even though the
signature itself is mathematically valid.

Usage:
    python revoke_key.py <key_id>            # revoke
    python revoke_key.py <key_id> --restore  # set back to ACTIVE
"""

import sys

import models
from database import SessionLocal


def main():
    if len(sys.argv) < 2:
        print("Usage: python revoke_key.py <key_id> [--restore]")
        return

    key_id = sys.argv[1]
    restore = "--restore" in sys.argv[2:]

    db = SessionLocal()
    try:
        key = db.query(models.CustomerKey).filter(models.CustomerKey.key_id == key_id).first()
        if key is None:
            print(f"No key found with key_id '{key_id}'")
            return

        key.status = models.KeyStatus.ACTIVE if restore else models.KeyStatus.REVOKED
        db.commit()
        print(f"Key {key_id[:16]}... (user_id {key.user_id}) is now {key.status.value}")
    finally:
        db.close()


if __name__ == "__main__":
    main()