"""
make_admin.py
Promotes an existing user to ADMIN role, for testing the admin
dashboard. There is no API endpoint for this deliberately -- granting
admin rights should never be self-service over HTTP.

Usage: python make_admin.py <username>
"""
import sys

from database import SessionLocal
import models


def main():
    if len(sys.argv) != 2:
        print("Usage: python make_admin.py <username>")
        return
    username = sys.argv[1]
    db = SessionLocal()
    user = db.query(models.User).filter(models.User.username == username).first()
    if not user:
        print(f"No user found with username '{username}'")
        db.close()
        return
    user.role = models.UserRole.ADMIN
    db.commit()
    print(f"User '{username}' is now an ADMIN.")
    db.close()


if __name__ == "__main__":
    main()