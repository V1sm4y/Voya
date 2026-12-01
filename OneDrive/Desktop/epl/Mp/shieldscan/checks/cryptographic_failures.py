"""A02: transport security, TLS, cookie transport and data-exposure checks."""

from __future__ import annotations

import re
import socket
import ssl
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urljoin, urlsplit

from shieldscan.checks.base import (
    ScanContext,
    build_finding,
    context_snippet,
    redact,
    response_evidence,
    unique_urls,
)

MODULE = "cryptographic_failures"

PRIVATE_KEY = re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")
AWS_KEY = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
GOOGLE_KEY = re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")
STRIPE_KEY = re.compile(r"\bsk_live_[0-9A-Za-z]{16,}\b")
JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
GENERIC_SECRET = re.compile(
    r"(?i)(api[_-]?key|secret|password|passwd|access[_-]?token|client[_-]?secret)\b"
    r"\s*[:=]\s*[\"']?([A-Za-z0-9_.\-]{8,})"
)
PLACEHOLDERS = {"changeme", "yourpassword", "your_password", "example", "password1", "xxxxxxxx"}

SENSITIVE_PARAMS = {"password", "passwd", "email", "ssn", "card", "creditcard", "token"}

SECRET_PATTERNS = (
    ("private_key", PRIVATE_KEY, "Private key block"),
    ("aws_access_key", AWS_KEY, "AWS access key identifier"),
    ("google_api_key", GOOGLE_KEY, "Google API key"),
    ("stripe_live_key", STRIPE_KEY, "Stripe live secret key"),
    ("json_web_token", JWT, "JSON Web Token"),
)


def run(ctx: ScanContext) -> list:
    """Run A02 checks and return findings."""
    findings: list = []
    findings.extend(check_transport(ctx))
    findings.extend(check_tls_certificate(ctx))
    findings.extend(check_sensitive_forms(ctx))
    findings.extend(check_cookie_secure(ctx))
    findings.extend(check_sensitive_parameters(ctx))
    findings.extend(check_sensitive_responses(ctx))
    return findings


def check_transport(ctx: ScanContext) -> list:
    """Flag unencrypted transport when the authorized target uses HTTP."""
    if ctx.scope.scheme != "http":
        return []
    responding = [
        point for point in ctx.crawl.endpoints
        if ctx.crawl.responses.get(point.url) and ctx.crawl.responses[point.url].ok
    ]
    if not responding:
        return []
    sample = responding[0]
    response = ctx.crawl.responses[sample.url]
    return [
        build_finding(
            ctx,
            module=MODULE,
            key="plaintext_transport",
            endpoint=sample.url,
            title="Application is served over unencrypted HTTP",
            description=(
                "The target was reached over plain HTTP. Credentials, session tokens and "
                "other sensitive data can be observed or modified in transit by a "
                "network-positioned attacker."
            ),
            detection_method=(
                "Target URL scheme inspection combined with successful plaintext HTTP "
                "response from the crawler."
            ),
            remediation=(
                "Enable HTTPS with a trusted certificate, redirect all HTTP traffic to "
                "HTTPS and send HSTS headers once HTTPS is verified."
            ),
            confidence="High",
            status="potential",
            evidence=[
                response_evidence(
                    response,
                    kind="plaintext_transport",
                    rationale="Successful response received over http:// without TLS.",
                )
            ],
            http_status=response.status_code,
            factors={"impact": 3, "exploitability": 2, "evidence_quality": 3},
        )
    ]


def check_tls_certificate(ctx: ScanContext) -> list:
    """Inspect the certificate using Python's SSL stack without invasive tests."""
    if ctx.scope.scheme != "https":
        return []
    findings: list = []
    host, port = ctx.scope.host, ctx.scope.port
    try:
        raw_socket = socket.create_connection((host, port), timeout=ctx.config.timeout)
        context = ssl.create_default_context()
        with context.wrap_socket(raw_socket, server_hostname=host) as tls_socket:
            version = tls_socket.version() or ""
            certificate = tls_socket.getpeercert()
            cipher = tls_socket.cipher()
    except ssl.SSLCertVerificationError as exc:
        return [
            build_finding(
                ctx,
                module=MODULE,
                key="tls_certificate",
                endpoint=f"https://{host}:{port}/",
                title="TLS certificate verification failed",
                description=(
                    f"Python's default trust store rejected the presented certificate: "
                    f"{str(exc)[:300]}. Clients may be unable to establish a trusted "
                    "session or may be trained to ignore warnings."
                ),
                detection_method="ssl.create_default_context().wrap_socket with hostname verification.",
                remediation=(
                    "Install a valid certificate from a trusted CA covering the target "
                    "hostname and keep the certificate chain complete."
                ),
                confidence="High",
                status="potential",
                evidence=[
                    {
                        "kind": "tls_verification_error",
                        "request": {"host": host, "port": port, "method": "TLS"},
                        "response": {},
                        "rationale": "Cert verification failed in Python default trust store.",
                        "data": {"error": str(exc)[:500]},
                    }
                ],
                factors={"impact": 2, "exploitability": 2, "evidence_quality": 3},
            )
        ]
    except (ssl.SSLError, OSError) as exc:
        return [
            build_finding(
                ctx,
                module=MODULE,
                key="tls_certificate",
                endpoint=f"https://{host}:{port}/",
                title="TLS handshake could not be validated",
                description=(
                    f"The TLS handshake did not complete normally: {type(exc).__name__}: "
                    f"{str(exc)[:200]}. The configuration could not be fully assessed."
                ),
                detection_method="Python ssl socket handshake (non-invasive).",
                remediation="Confirm TLS is configured with a modern protocol and valid certificate.",
                confidence="Low",
                status="informational",
                evidence=[
                    {
                        "kind": "tls_handshake_error",
                        "request": {"host": host, "port": port, "method": "TLS"},
                        "response": {},
                        "rationale": "TLS handshake failure is an observation, not proof of a flaw.",
                        "data": {"error": str(exc)[:400]},
                    }
                ],
                factors={"impact": 1, "exploitability": 0, "evidence_quality": 1},
            )
        ]

    target = f"https://{host}:{port}/"
    if version and version < "TLSv1.2":
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="tls_certificate",
                endpoint=target,
                title="Deprecated TLS protocol version negotiated",
                description=f"The server negotiated {version}, which is below TLS 1.2.",
                detection_method="Python ssl socket protocol version inspection.",
                remediation="Disable TLS 1.0/1.1 and require TLS 1.2 or newer.",
                confidence="High",
                status="potential",
                evidence=[
                    {
                        "kind": "tls_version",
                        "request": {"host": host, "port": port},
                        "response": {"tls_version": version, "cipher": str(cipher)},
                        "rationale": "Negotiated protocol is below the TLS 1.2 baseline.",
                        "data": {},
                    }
                ],
                factors={"impact": 3, "exploitability": 2, "evidence_quality": 3},
            )
        )
    not_after = (certificate or {}).get("notAfter")
    if not_after:
        try:
            remaining = (
                datetime.strptime(not_after, "%b %d %H:%M:%S %Y %Z")
                .replace(tzinfo=timezone.utc)
                - datetime.now(timezone.utc)
            ).days
        except ValueError:
            remaining = None
        if remaining is not None and remaining < 30:
            findings.append(
                build_finding(
                    ctx,
                    module=MODULE,
                    key="tls_certificate",
                    endpoint=target,
                    title=f"TLS certificate expires in {remaining} day(s)",
                    description="A certificate nearing expiry can cause sudden availability and trust failures.",
                    detection_method="Certificate notAfter parsing via Python ssl.",
                    remediation="Renew the certificate and automate renewal well before expiry.",
                    confidence="High",
                    status="informational",
                    evidence=[
                        {
                            "kind": "tls_expiry",
                            "request": {"host": host, "port": port},
                            "response": {
                                "subject": certificate.get("subject"),
                                "issuer": certificate.get("issuer"),
                                "notAfter": not_after,
                            },
                            "rationale": "Certificate validity window is under 30 days.",
                            "data": {"days_remaining": remaining},
                        }
                    ],
                    factors={"impact": 1, "exploitability": 0, "evidence_quality": 3},
                )
            )
    return findings


def check_sensitive_forms(ctx: ScanContext) -> list:
    """Flag credential forms whose action/page is transmitted over HTTP."""
    findings = []
    for form in ctx.crawl.forms:
        if not form.has_password_field:
            continue
        try:
            action = ctx.scope.canonicalize(urljoin(form.url, form.action))
        except Exception:
            continue
        if action.startswith("https://") and form.url.startswith("https://"):
            continue
        response = ctx.crawl.responses.get(form.url)
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="sensitive_form_http",
                endpoint=action,
                title="Credential form submits over unencrypted HTTP",
                description=(
                    "A form containing a password field is served and/or submitted over "
                    "plain HTTP, exposing credentials to interception."
                ),
                detection_method="Form extraction from crawled HTML with password-field detection.",
                remediation=(
                    "Serve the form and its submission endpoint exclusively over HTTPS "
                    "and reject plaintext requests."
                ),
                confidence="High",
                status="potential",
                evidence=[
                    {
                        "kind": "sensitive_form",
                        "request": {"method": form.method, "url": action},
                        "response": response.evidence(body_limit=600) if response else {},
                        "rationale": "Password field present in a form using http:// transport.",
                        "data": {
                            "fields": form.fields,
                            "page_url": form.url,
                            "action": form.action,
                        },
                    }
                ],
                http_status=response.status_code if response else None,
                factors={"impact": 3, "exploitability": 2, "evidence_quality": 3},
            )
        )
    return findings


def check_cookie_secure(ctx: ScanContext) -> list:
    """Check Secure attribute on cookies set by HTTPS responses."""
    seen: set[str] = set()
    findings = []
    for url in unique_urls(ctx):
        if not url.startswith("https://"):
            continue
        response = ctx.crawl.responses[url]
        for cookie in response.cookies:
            name = cookie.get("name", "")
            if not name or cookie.get("secure") or name in seen:
                continue
            seen.add(name)
            findings.append(
                build_finding(
                    ctx,
                    module=MODULE,
                    key="insecure_cookie_secure",
                    endpoint=url,
                    title=f"Cookie '{name}' is missing the Secure attribute",
                    description=(
                        "A cookie set over HTTPS lacks the Secure attribute, which can "
                        "allow the browser to send it over plaintext HTTP if the site is "
                        "also reachable over HTTP."
                    ),
                    detection_method="Parsing of Set-Cookie attributes from HTTPS responses.",
                    remediation="Set Secure on all session and authentication cookies.",
                    confidence="High",
                    status="potential",
                    evidence=[
                        response_evidence(
                            response,
                            kind="cookie_secure",
                            rationale="Set-Cookie header without Secure on an HTTPS response.",
                            data={"cookie": cookie},
                        )
                    ],
                    http_status=response.status_code,
                    factors={"impact": 2, "exploitability": 2, "evidence_quality": 3},
                )
            )
    return findings


def check_sensitive_parameters(ctx: ScanContext) -> list:
    """Detect sensitive values placed in URLs of discovered endpoints."""
    findings = []
    for url in unique_urls(ctx):
        params = dict(parse_qsl(urlsplit(url).query, keep_blank_values=True))
        exposed = sorted({key for key, value in params.items() if key.lower() in SENSITIVE_PARAMS and value})
        if not exposed:
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="sensitive_data_response",
                endpoint=url,
                title="Sensitive parameter values present in URL",
                description=(
                    f"Sensitive values ({', '.join(exposed)}) were observed in a query-string URL. "
                    "URLs are commonly logged, cached and shared, unlike request bodies."
                ),
                detection_method="Crawled URL query parameter name inspection (values redacted).",
                remediation="Send sensitive data only in POST bodies over HTTPS and avoid logging URLs with secrets.",
                confidence="High",
                status="potential",
                evidence=[
                    {
                        "kind": "sensitive_url_parameter",
                        "request": {"method": "GET", "url": url},
                        "response": {},
                        "rationale": "Sensitive parameter names observed in the URL query string.",
                        "data": {"parameters": exposed},
                    }
                ],
                factors={"impact": 2, "exploitability": 1, "evidence_quality": 3},
            )
        )
    return findings


def check_sensitive_responses(ctx: ScanContext) -> list:
    """Look for exposed secrets in crawled response bodies."""
    findings = []
    for url in unique_urls(ctx):
        response = ctx.crawl.responses[url]
        body = response.text[:200_000]
        matches: list[tuple[str, str, str]] = []
        for key, pattern, label in SECRET_PATTERNS:
            match = pattern.search(body)
            if match:
                matches.append((key, label, match.group(0)))
        generic = GENERIC_SECRET.search(body)
        if generic and generic.group(2).lower() not in PLACEHOLDERS:
            matches.append(("generic_secret", "Hard-coded credential", generic.group(0)))
        for key, label, value in matches[:3]:
            snippet = context_snippet(body, value[:80])
            for token in re.findall(r"[A-Za-z0-9_.\-]{8,}", value):
                snippet = snippet.replace(token, redact(token))
            evidence_item = response_evidence(
                response,
                kind="exposed_secret",
                rationale=f"Pattern for {label} matched in response body (value redacted).",
                data={
                    "pattern": key,
                    "redacted_match": redact(value),
                    "redacted_excerpt": snippet[:600],
                },
            )
            excerpt = str(evidence_item.response.get("response_excerpt", ""))
            for token in re.findall(r"[A-Za-z0-9_.\-]{8,}", value):
                excerpt = excerpt.replace(token, redact(token))
            evidence_item.response["response_excerpt"] = excerpt[:2400]
            findings.append(
                build_finding(
                    ctx,
                    module=MODULE,
                    key="sensitive_data_response",
                    endpoint=url,
                    title=f"Potential exposed {label.lower()} in response body",
                    description=(
                        f"A response contains a string matching the signature of a {label.lower()}. "
                        "If this is a real secret it must be rotated immediately; evidence "
                        "is redacted."
                    ),
                    detection_method="Pattern-based inspection of crawled response bodies with redaction.",
                    remediation=(
                        "Remove the secret from client-visible responses, rotate it, and "
                        "store secrets in a server-side secret manager."
                    ),
                    confidence="High" if key != "generic_secret" else "Medium",
                    status="potential",
                    evidence=[evidence_item],
                    http_status=response.status_code,
                    factors={"impact": 3, "exploitability": 2, "evidence_quality": 3},
                )
            )
    return findings
