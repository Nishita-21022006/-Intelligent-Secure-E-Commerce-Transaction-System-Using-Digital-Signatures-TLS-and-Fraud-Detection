"""
seed_products.py
Inserts a sample product catalogue. Safe to re-run: skips products that
already exist by name.
"""

from database import SessionLocal
import models

SAMPLE_PRODUCTS = [
    {"name": "Wireless Mouse", "description": "2.4GHz wireless mouse", "price_minor": 79900, "category": "electronics", "stock": 50},
    {"name": "Running Shoes", "description": "Lightweight running shoes", "price_minor": 249900, "category": "clothing", "stock": 30},
    {"name": "Basmati Rice 5kg", "description": "Premium basmati rice", "price_minor": 64900, "category": "groceries", "stock": 100},
    {"name": "Noise Cancelling Headphones", "description": "Over-ear ANC headphones", "price_minor": 599900, "category": "electronics", "stock": 20},
    {"name": "Leather Wallet", "description": "Genuine leather wallet", "price_minor": 149900, "category": "luxury", "stock": 40},
    {"name": "Novel: The Silent Peak", "description": "Fiction paperback", "price_minor": 39900, "category": "books", "stock": 60},
    {"name": "Weekend Getaway Voucher", "description": "Travel voucher", "price_minor": 999900, "category": "travel", "stock": 15},
]


def main():
    db = SessionLocal()
    for item in SAMPLE_PRODUCTS:
        if db.query(models.Product).filter(models.Product.name == item["name"]).first():
            continue
        db.add(models.Product(**item))
    db.commit()
    print(f"Product catalogue now has {db.query(models.Product).count()} products.")
    db.close()


if __name__ == "__main__":
    main()