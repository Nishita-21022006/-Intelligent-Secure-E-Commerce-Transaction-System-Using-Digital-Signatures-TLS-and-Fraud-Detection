"""
rate_limiter.py
Shared SlowAPI limiter instance. Lives in its own module so route
files can import it without a circular import through main.py.
Limits are tracked per client IP address.
"""

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)