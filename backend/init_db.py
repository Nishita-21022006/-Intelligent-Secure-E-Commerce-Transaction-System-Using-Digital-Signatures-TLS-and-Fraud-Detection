"""
init_db.py
Run this once to create data/app.db and all tables defined in models.py.
Safe to re-run: create_all() only creates tables that don't already exist.
"""

from database import Base, engine
import models  # noqa: F401  (import needed so models register with Base)

Base.metadata.create_all(bind=engine)
print("Database initialized at:", engine.url.database)
print("Tables created:", list(Base.metadata.tables.keys()))