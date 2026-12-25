# TLS and X.509 certificate tests

Run: 2026-12-07 11:55. Client: Python `ssl` with full verification (certificate chain, validity dates, hostname). Test certificates are signed by a private test CA, so each scenario fails for exactly one reason.

| # | Scenario | Expected | Actual | As expected |
|---|---|---|---|---|
| 1 | Valid certificate (signed by trusted CA, in date, right hostname) | Connection succeeds | Connected, TLSv1.3, TLS_AES_256_GCM_SHA384 | Yes |
| 2 | Expired certificate | Rejected: certificate has expired | certificate rejected: certificate has expired | Yes |
| 3 | Wrong hostname (certificate issued for shop.example.com) | Rejected: hostname mismatch | certificate rejected: Hostname mismatch, certificate is not valid for 'localhost'. | Yes |
| 4 | Untrusted issuer (client does not trust the test CA) | Rejected: unable to verify issuer | certificate rejected: unable to get local issuer certificate | Yes |
| 5 | Old protocol (client limited to TLS 1.1) | Rejected: server requires TLS 1.2 or newer | TLS handshake failed: TLSV1_ALERT_PROTOCOL_VERSION | Yes |
| 6 | Real backend, system trust store (self-signed certificate) | Rejected: self-signed, untrusted | certificate rejected: self-signed certificate | Yes |
| 7 | Real backend, its own certificate trusted (pinned) | Connection succeeds over TLS 1.2+ | Connected, TLSv1.3, TLS_AES_256_GCM_SHA384 | Yes |
| 8 | Real backend, client limited to TLS 1.1 | Rejected: backend refuses TLS older than 1.2 | TLS handshake failed: UNEXPECTED_EOF_WHILE_READING | Yes |
