"""
rate_limit_demo.py
Phase 7, attack scenario #11: simulates a password brute-force attack
by sending repeated login attempts to the live HTTPS server. The first
5 attempts per minute reach the login logic (401 wrong password);
after that SlowAPI blocks the caller with 429 Too Many Requests.

Uses an unverified SSL context only because the local demo server uses
a self-signed certificate.
"""

import json
import ssl
import urllib.error
import urllib.request

URL = "https://127.0.0.1:8443/auth/login"
ATTEMPTS = 8

ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE


def attempt_login(n: int) -> None:
    body = json.dumps({"username": "brute_force_target", "password": f"guess-{n}"}).encode("utf-8")
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, context=ssl_context) as resp:
            print(f"Attempt {n}: {resp.status} {resp.read().decode()}")
    except urllib.error.HTTPError as e:
        print(f"Attempt {n}: {e.code} {e.read().decode()}")


if __name__ == "__main__":
    print(f"Sending {ATTEMPTS} rapid login attempts to {URL}\n")
    for i in range(1, ATTEMPTS + 1):
        attempt_login(i)