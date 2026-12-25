"""
add_products.py
Adds 18 electronics products. With the 2 electronics already in the
catalogue (Wireless Mouse, Noise Cancelling Headphones) the store shows
20 products.

Safe to run more than once: a product whose name already exists is
skipped, and existing products, orders and users are never changed.
The store only lists category "electronics" (see STORE_CATEGORIES in
frontend/js/products.js); older products stay in the database so past
orders keep their names.

"electronics" is one of the 7 categories the fraud model was trained on,
so these products are scored exactly like the existing ones.

Run from the backend folder (the server can stay running):
    python add_products.py
"""

import models
from database import SessionLocal

CATEGORY = "electronics"

# (name, description, price in paise, stock)
NEW_PRODUCTS = [
    # Accessories
    ("Wired Earphones with Mic", "In-line mic and volume control, tangle-free cable.", 49900, 120),
    ("64GB USB 3.0 Pen Drive", "Metal body, up to 100 MB/s read speed.", 59900, 90),
    ("Smart LED Bulb (Pack of 2)", "16 million colours, works with Alexa and Google Assistant.", 89900, 70),
    ("USB-C Fast Charger 30W", "Charges a phone to 50% in about 30 minutes.", 129900, 80),
    ("Gaming Mouse RGB", "12,000 DPI sensor, 6 programmable buttons.", 149900, 45),
    ("Power Bank 20000mAh", "Two USB ports and USB-C, 22.5W fast charging.", 179900, 60),
    # Audio and wearables
    ("Bluetooth Speaker", "Portable 10W speaker, 12-hour battery, splash resistant.", 199900, 40),
    ("True Wireless Earbuds", "Active noise cancellation, 30-hour total battery.", 249900, 50),
    ("Smartwatch Fitness Band", "Heart-rate, SpO2 and sleep tracking, 7-day battery.", 349900, 35),
    # Computing
    ("1080p Webcam", "Full HD video with dual microphones for video calls.", 219900, 30),
    ("Mechanical Keyboard", "Hot-swappable switches, RGB backlight, USB-C.", 429900, 25),
    ("Wi-Fi 6 Router", "Dual-band AX1800, covers a 3-bedroom home.", 499900, 20),
    ("External SSD 1TB", "USB-C, up to 1,050 MB/s, pocket-sized.", 749900, 25),
    ("24-inch Full HD Monitor", "IPS panel, 75Hz, HDMI and VGA.", 999900, 15),
    # Premium
    ("10-inch Tablet", "128GB storage, 8,000mAh battery, stylus support.", 1499900, 12),
    ("Android Smartphone 128GB", "6.5-inch AMOLED display, 50MP camera, 5G.", 1899900, 18),
    ("Smart TV 43-inch 4K", "Ultra HD with HDR, built-in streaming apps.", 2799900, 8),
    ("Laptop 14-inch Ryzen 5", "16GB RAM, 512GB SSD, backlit keyboard.", 5499900, 6),
]


def main():
    db = SessionLocal()
    try:
        existing = {name for (name,) in db.query(models.Product.name).all()}
        added = 0
        for name, description, price_minor, stock in NEW_PRODUCTS:
            if name in existing:
                print(f"  skipped (already exists): {name}")
                continue
            db.add(models.Product(name=name, description=description, price_minor=price_minor,
                                  category=CATEGORY, stock=stock))
            added += 1
            print(f"  added: {name}  (Rs {price_minor / 100:,.2f})")
        db.commit()
        electronics = db.query(models.Product).filter(models.Product.category == CATEGORY).count()
        print(f"\nAdded {added} product(s). The store now lists {electronics} electronics products.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
