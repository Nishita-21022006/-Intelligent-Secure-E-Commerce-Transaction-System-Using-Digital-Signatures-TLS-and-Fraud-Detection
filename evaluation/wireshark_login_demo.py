"""
wireshark_login_demo.py
Sends one login request with a FAKE, recognisable password so you can
compare the traffic in Wireshark:

    python evaluation\\wireshark_login_demo.py http    -> http://127.0.0.1:8001  (plain HTTP)
    python evaluation\\wireshark_login_demo.py https   -> https://127.0.0.1:8443 (TLS)

Over HTTP the password is readable in the captured packets; over HTTPS only
encrypted "Application Data" is visible. The account doesn't need to exist:
a 401 "Incorrect username or password" reply is fine, because the point is
what travelled over the network, not whether login succeeded.

Never use a real password here.
"""

import json
import ssl
import sys
import urllib.error
import urllib.request

DEMO_USERNAME = "wireshark_demo"
DEMO_PASSWORD = "Demo-Password-123"
TARGETS = {
    "http": "http://127.0.0.1:8001/auth/login",
    "https": "https://127.0.0.1:8443/auth/login",
}


def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if mode not in TARGETS:
        sys.exit("Usage: python evaluation\\wireshark_login_demo.py http|https")

    url = TARGETS[mode]
    body = json.dumps({"username": DEMO_USERNAME, "password": DEMO_PASSWORD}).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")

    # The demo server uses a self-signed certificate. Encryption is identical
    # either way; skipping verification only affects who the client trusts.
    context = ssl._create_unverified_context() if mode == "https" else None

    print(f"Sending login for '{DEMO_USERNAME}' with password '{DEMO_PASSWORD}' to {url}")
    try:
        with urllib.request.urlopen(request, context=context, timeout=10) as response:
            print(f"Server replied {response.status}")
    except urllib.error.HTTPError as e:
        print(f"Server replied {e.code}: {e.read().decode('utf-8', 'replace')}")
    except urllib.error.URLError as e:
        print(f"Could not connect: {e.reason}. Is the server for '{mode}' running?")


if __name__ == "__main__":
    main()