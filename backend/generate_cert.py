"""
generate_cert.py
Generates a self-signed X.509 certificate and private key for running
the backend over HTTPS locally (Phase 7: TLS/HTTPS). This is for
academic/demo purposes only -- a self-signed cert is not trusted by
browsers by default, which is itself one of the attack scenarios
(invalid/untrusted TLS certificate) this project demonstrates.
"""

import datetime
import ipaddress
import os

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

CERT_DIR = os.path.join(os.path.dirname(__file__), "certs")
KEY_PATH = os.path.join(CERT_DIR, "key.pem")
CERT_PATH = os.path.join(CERT_DIR, "cert.pem")


def main():
    os.makedirs(CERT_DIR, exist_ok=True)

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Intelligent Secure E-Commerce Project"),
        x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
    ])

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
            ]),
            critical=False,
        )
        .sign(private_key, hashes.SHA256())
    )

    with open(KEY_PATH, "wb") as f:
        f.write(private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        ))

    with open(CERT_PATH, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    print(f"Private key written to: {KEY_PATH}")
    print(f"Certificate written to: {CERT_PATH}")
    print("Valid for 365 days, for localhost / 127.0.0.1")


if __name__ == "__main__":
    main()