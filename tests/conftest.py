"""
conftest.py
Shared pytest setup: makes backend/ and datasets/ importable from the
tests, and disables the login rate limiter during tests.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

for folder in ("backend", "datasets"):
    path = os.path.join(PROJECT_ROOT, folder)
    if path not in sys.path:
        sys.path.insert(0, path)

from rate_limiter import limiter  # noqa: E402

# Tests log in many times within seconds; the real 5/minute login limit
# would turn those into 429s. Rate limiting itself is demonstrated
# separately against the live server (Phase 7, scenario #11).
limiter.enabled = False