"""
tls_cert_tests.py
Module 4 (TLS and X.509): demonstrates how certificate validation protects
the client. Each scenario differs from a valid connection in exactly one
way, so each failure has exactly one cause.

How it works:
  1. Creates a private test Certificate Authority (CA) and, signed by it,
     three server certificates: valid, expired, and issued for the wrong
     hostname. These live only in evaluation/tls/certs/ and are never
     installed on the computer.
  2. Starts small local HTTPS servers, one per certificate.
  3. Connects to each as a client that trusts only the test CA, and
     records whether the TLS handshake succeeded, the TLS version and
     cipher, or the exact validation error.
  4. Also checks the real backend (https://127.0.0.1:8443), if running:
     with the system's default trust store (expect: self-signed, untrusted)
     and with the backend's own certificate pinned (expect: success).
  5. Checks that a client limited to TLS 1.1 is refused, by the test
     server and by the real backend.

Run from the project root (backend may be running or not):
    python evaluation\\tls_cert_tests.py

Outputs: evaluation/tls/tls_test_results.md and .json
"""

import datetime
import ipaddress
import json
import os
import socket
import ssl
import threading
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
OUT_DIR = os.path.join(EVAL_DIR, "tls")
CERT_DIR = os.path.join(OUT_DIR, "certs")
BACKEND_CERT = os.path.join(PROJECT_ROOT, "backend", "certs", "cert.pem")
BACKEND_ADDRESS = ("127.0.0.1", 8443)
HOSTNAME = "localhost"  # the name the client expects the server to prove

os.makedirs(CERT_DIR, exist_ok=True)
UTC = datetime.timezone.utc


# ---------------------------------------------------------------- certificates

def _key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _name(common_name):
    return x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Secure E-Commerce TLS Test"),
        x509.NameAttribute(NameOID.COMMON_NAME, common_name),
    ])


def _write(name, cert, key=None):
    cert_path = os.path.join(CERT_DIR, f"{name}.crt")
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    key_path = None
    if key is not None:
        key_path = os.path.join(CERT_DIR, f"{name}.key")
        with open(key_path, "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                      serialization.NoEncryption()))
    return cert_path, key_path


def make_ca():
    key = _key()
    now = datetime.datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(_name("Secure E-Commerce Test CA"))
        .issuer_name(_name("Secure E-Commerce Test CA"))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                     content_commitment=False, key_encipherment=False, data_encipherment=False,
                                     key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
        .sign(key, hashes.SHA256())
    )
    return cert, key


def make_server_cert(ca_cert, ca_key, names, not_before, not_after):
    key = _key()
    san = [x509.IPAddress(ipaddress.ip_address(n)) if n.replace(".", "").isdigit() else x509.DNSName(n) for n in names]
    cert = (
        x509.CertificateBuilder()
        .subject_name(_name(names[0]))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        # Key identifiers link the certificate to its issuer. Python 3.13+
        # verifies strictly and rejects certificates without them.
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    return cert, key


# ---------------------------------------------------------------- local HTTPS servers

class _Health(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def start_https_server(cert_path, key_path):
    server = HTTPServer(("127.0.0.1", 0), _Health)  # port 0 = any free port
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert_path, key_path)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ---------------------------------------------------------------- client

def try_connect(address, context, server_hostname=HOSTNAME):
    """TLS handshake + one GET /health. Returns a result dict, never raises."""
    try:
        with socket.create_connection(address, timeout=5) as raw:
            with context.wrap_socket(raw, server_hostname=server_hostname) as tls:
                tls.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                reply = tls.recv(4096).decode("latin-1")
                return {
                    "connected": True,
                    "tls_version": tls.version(),
                    "cipher": tls.cipher()[0],
                    "http_status": reply.split("\r\n", 1)[0],
                    "error": None,
                }
    except ssl.SSLCertVerificationError as e:
        return {"connected": False, "error": f"certificate rejected: {e.verify_message}"}
    except ssl.SSLError as e:
        return {"connected": False, "error": f"TLS handshake failed: {e.reason or e}"}
    except OSError as e:
        return {"connected": False, "error": f"no connection: {e.strerror or e}"}


def client_context(cafile=None, max_version=None):
    """A normal verifying client: checks the chain, the dates and the hostname."""
    context = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    if max_version is not None:
        with warnings.catch_warnings():  # TLS 1.1 is deprecated: that's the point of the test
            warnings.simplefilter("ignore", DeprecationWarning)
            context.maximum_version = max_version
        context.minimum_version = ssl.TLSVersion.MINIMUM_SUPPORTED
        context.set_ciphers("DEFAULT:@SECLEVEL=0")  # let the client even offer old versions
    return context


# ---------------------------------------------------------------- scenarios

def run():
    ca_cert, ca_key = make_ca()
    ca_path, _ = _write("test_ca", ca_cert)
    now = datetime.datetime.now(UTC)
    day = datetime.timedelta(days=1)

    certs = {
        "valid": make_server_cert(ca_cert, ca_key, ["localhost", "127.0.0.1"], now - day, now + 30 * day),
        "expired": make_server_cert(ca_cert, ca_key, ["localhost", "127.0.0.1"], now - 60 * day, now - day),
        "wrong_host": make_server_cert(ca_cert, ca_key, ["shop.example.com"], now - day, now + 30 * day),
    }
    servers = {}
    for name, (cert, key) in certs.items():
        servers[name] = start_https_server(*_write(name, cert, key))

    def local(name):
        return ("127.0.0.1", servers[name].server_address[1])

    trusting_test_ca = client_context(cafile=ca_path)
    results = []

    def record(scenario, expected, outcome, passed_if):
        outcome["scenario"] = scenario
        outcome["expected"] = expected
        outcome["as_expected"] = passed_if(outcome)
        results.append(outcome)

    record("Valid certificate (signed by trusted CA, in date, right hostname)", "Connection succeeds",
           try_connect(local("valid"), trusting_test_ca), lambda o: o["connected"])
    record("Expired certificate", "Rejected: certificate has expired",
           try_connect(local("expired"), trusting_test_ca),
           lambda o: not o["connected"] and "expired" in o["error"])
    record("Wrong hostname (certificate issued for shop.example.com)", "Rejected: hostname mismatch",
           try_connect(local("wrong_host"), trusting_test_ca),
           lambda o: not o["connected"] and "hostname" in o["error"].lower())
    record("Untrusted issuer (client does not trust the test CA)", "Rejected: unable to verify issuer",
           try_connect(local("valid"), client_context()),
           lambda o: not o["connected"] and "certificate rejected" in o["error"])
    record("Old protocol (client limited to TLS 1.1)", "Rejected: server requires TLS 1.2 or newer",
           try_connect(local("valid"), client_context(cafile=ca_path, max_version=ssl.TLSVersion.TLSv1_1)),
           lambda o: not o["connected"])

    # The real backend, if it's running.
    if os.path.exists(BACKEND_CERT):
        record("Real backend, system trust store (self-signed certificate)", "Rejected: self-signed, untrusted",
               try_connect(BACKEND_ADDRESS, client_context()),
               lambda o: not o["connected"] and ("self-signed" in o["error"] or "self signed" in o["error"]))
        record("Real backend, its own certificate trusted (pinned)", "Connection succeeds over TLS 1.2+",
               try_connect(BACKEND_ADDRESS, client_context(cafile=BACKEND_CERT)),
               lambda o: o["connected"] and o["tls_version"] in ("TLSv1.2", "TLSv1.3"))
        record("Real backend, client limited to TLS 1.1", "Rejected: backend refuses TLS older than 1.2",
               try_connect(BACKEND_ADDRESS, client_context(cafile=BACKEND_CERT, max_version=ssl.TLSVersion.TLSv1_1)),
               lambda o: not o["connected"] and not o["error"].startswith("no connection"))
        for r in results[-3:]:
            if r["error"] and r["error"].startswith("no connection"):
                r["as_expected"] = None  # backend not running: skipped, not failed

    for server in servers.values():
        server.shutdown()
    return results


def write_report(results):
    with open(os.path.join(OUT_DIR, "tls_test_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# TLS and X.509 certificate tests",
        "",
        f"Run: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}. Client: Python `ssl` with full verification "
        "(certificate chain, validity dates, hostname). Test certificates are signed by a private test CA, so each "
        "scenario fails for exactly one reason.",
        "",
        "| # | Scenario | Expected | Actual | As expected |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(results, 1):
        actual = (f"Connected, {r['tls_version']}, {r['cipher']}" if r["connected"] else r["error"])
        verdict = {True: "Yes", False: "**No**", None: "Skipped (backend not running)"}[r["as_expected"]]
        lines.append(f"| {i} | {r['scenario']} | {r['expected']} | {actual} | {verdict} |")
    with open(os.path.join(OUT_DIR, "tls_test_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    results = run()
    write_report(results)
    width = max(len(r["scenario"]) for r in results)
    print()
    for r in results:
        verdict = {True: "PASS", False: "FAIL", None: "SKIP"}[r["as_expected"]]
        actual = f"connected, {r['tls_version']}, {r['cipher']}" if r["connected"] else r["error"]
        print(f"[{verdict}] {r['scenario']:<{width}}  ->  {actual}")
    print(f"\nSaved {os.path.relpath(os.path.join(OUT_DIR, 'tls_test_results.md'), PROJECT_ROOT)}")


if __name__ == "__main__":
    main()