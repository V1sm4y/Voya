"""A05: security header, cookie, exposure and server configuration checks."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin

from shieldscan.checks.base import (
    ScanContext,
    build_finding,
    response_evidence,
    unique_urls,
)

MODULE = "misconfiguration"

DIRECTORY_LISTING = re.compile(
    r"(<title>\s*index of\s*/|<h1>\s*index of\s*/|parent directory|directory listing)",
    re.IGNORECASE,
)

SENSITIVE_CONTENT: dict[str, re.Pattern[str]] = {
    ".env": re.compile(r"(?i)(^[A-Z0-9_]*(PASSWORD|SECRET|KEY|TOKEN)[A-Z0-9_]*\s*=|APP_ENV|DB_HOST)"),
    ".git/config": re.compile(r"(\[core\]|repositoryformatversion|\[remote)", re.IGNORECASE),
    ".git/head": re.compile(r"ref:\s*refs/heads/", re.IGNORECASE),
    ".svn/entries": re.compile(r"(?i)(dir|file|http://|https://)"),
    "config.php": re.compile(r"(<\?php|DB_PASSWORD|database_password|dbpass)", re.IGNORECASE),
    "web.config": re.compile(r"(?i)<configuration|connectionstring"),
    "wp-config.php": re.compile(r"(?i)(DB_NAME|DB_USER|DB_PASSWORD|WP_DEBUG)"),
    "application.yml": re.compile(r"(?i)(datasource|password|spring:|server:)"),
    "application.properties": re.compile(r"(?i)(spring\.datasource|password)"),
    "docker-compose.yml": re.compile(r"(?i)(version:|services:|image:|environment:)"),
    "dockerfile": re.compile(r"(?i)(from\s+\w+|run\s+|copy\s+)"),
    "backup.sql": re.compile(r"(?i)(create table|insert into|drop table)"),
    "dump.sql": re.compile(r"(?i)(create table|insert into|drop table)"),
    ".htaccess": re.compile(r"(?i)(rewriterule|order allow|deny from|auth)"),
    "crossdomain.xml": re.compile(r"(?i)<cross-domain-policy"),
    "server.key": re.compile(r"-----BEGIN .*PRIVATE KEY-----"),
    "private.key": re.compile(r"-----BEGIN .*PRIVATE KEY-----"),
}

SESSION_COOKIE_NAMES = ("session", "sess", "sid", "auth", "token", "jwt", "phpsessid", "jsessionid")


def run(ctx: ScanContext) -> list:
    """Run A05 checks and return findings."""
    findings: list = []
    findings.extend(check_security_headers(ctx))
    findings.extend(check_cookie_flags(ctx))
    findings.extend(check_directory_listing(ctx))
    findings.extend(check_sensitive_files(ctx))
    findings.extend(check_verbose_banners(ctx))
    findings.extend(check_http_methods(ctx))
    return findings


def representative_responses(ctx: ScanContext) -> list[tuple[str, Any]]:
    """Return the seed response as the representative header sample."""
    chosen: list[tuple[str, Any]] = []
    canonical = ctx.scope.canonicalize(ctx.target_url)
    response = ctx.crawl.responses.get(canonical)
    if response and response.ok:
        chosen.append((canonical, response))
    return chosen


def header_finding(
    ctx: ScanContext,
    *,
    endpoint: str,
    response: Any,
    key: str,
    title: str,
    description: str,
    remediation: str,
    confidence: str = "High",
    factors: dict[str, int] | None = None,
) -> dict:
    """Build a misconfiguration finding for a missing/weak header."""
    return build_finding(
        ctx,
        module=MODULE,
        key=key,
        endpoint=endpoint,
        title=title,
        description=description,
        detection_method="Inspection of response headers from in-scope GET responses.",
        remediation=remediation,
        confidence=confidence,
        status="potential",
        evidence=[
            response_evidence(
                response,
                kind="security_header",
                rationale=title,
                data={"observed_headers": dict(response.headers)},
            )
        ],
        http_status=response.status_code,
        factors=factors or {"impact": 2, "exploitability": 1, "evidence_quality": 3},
    )


def check_security_headers(ctx: ScanContext) -> list:
    """Check for missing or weak security headers on representative responses."""
    findings: list = []
    for endpoint, response in representative_responses(ctx):
        headers = {key.lower(): value for key, value in response.headers.items()}
        csp = headers.get("content-security-policy", "")
        frame_options = headers.get("x-frame-options", "")
        has_frame_ancestors = "frame-ancestors" in csp.lower()

        if not csp:
            findings.append(
                header_finding(
                    ctx,
                    endpoint=endpoint,
                    response=response,
                    key="security_header",
                    title="Content-Security-Policy header is missing",
                    description=(
                        "No Content-Security-Policy was observed. CSP provides defense in "
                        "depth against XSS and data injection; this is a hardening gap, "
                        "not proof of an exploitable vulnerability."
                    ),
                    remediation=(
                        "Deploy a restrictive CSP starting with default-src 'self', "
                        "avoid unsafe-inline/unsafe-eval, and monitor violations."
                    ),
                    factors={"impact": 2, "exploitability": 1, "evidence_quality": 3},
                )
            )
        else:
            csp_lower = csp.lower()
            weak_tokens = [
                token
                for token in ("'unsafe-inline'", "'unsafe-eval'", "script-src *", "default-src *")
                if token in csp_lower
            ]
            if weak_tokens:
                findings.append(
                    header_finding(
                        ctx,
                        endpoint=endpoint,
                        response=response,
                        key="weak_csp",
                        title=f"Weak Content-Security-Policy ({', '.join(weak_tokens)})",
                        description=(
                            "The CSP contains directives that substantially weaken XSS "
                            "protection. This is a configuration weakness requiring "
                            "context-specific review."
                        ),
                        remediation=(
                            "Remove unsafe-inline/unsafe-eval and wildcard sources; use "
                            "nonces, hashes or strict host allowlists."
                        ),
                        factors={"impact": 2, "exploitability": 1, "evidence_quality": 3},
                    )
                )

        if not frame_options and not has_frame_ancestors:
            findings.append(
                header_finding(
                    ctx,
                    endpoint=endpoint,
                    response=response,
                    key="security_header",
                    title="Clickjacking protection is missing",
                    description=(
                        "Neither X-Frame-Options nor CSP frame-ancestors was observed. "
                        "Framing protection is a defense-in-depth control."
                    ),
                    remediation=(
                        "Send X-Frame-Options: DENY (or SAMEORIGIN) and/or CSP "
                        "frame-ancestors 'none'."
                    ),
                    factors={"impact": 2, "exploitability": 1, "evidence_quality": 3},
                )
            )

        if "x-content-type-options" not in headers:
            findings.append(
                header_finding(
                    ctx,
                    endpoint=endpoint,
                    response=response,
                    key="security_header",
                    title="X-Content-Type-Options header is missing",
                    description=(
                        "Without 'nosniff', browsers may MIME-sniff responses and interpret "
                        "non-script content as executable."
                    ),
                    remediation="Send X-Content-Type-Options: nosniff on all responses.",
                    factors={"impact": 1, "exploitability": 1, "evidence_quality": 3},
                )
            )

        if endpoint.startswith("https://"):
            hsts = headers.get("strict-transport-security")
            if not hsts:
                findings.append(
                    header_finding(
                        ctx,
                        endpoint=endpoint,
                        response=response,
                        key="security_header",
                        title="HTTP Strict-Transport-Security is missing on HTTPS endpoint",
                        description=(
                            "HSTS was not observed on an HTTPS response, leaving users "
                            "susceptible to protocol downgrade on subsequent visits."
                        ),
                        remediation="Send Strict-Transport-Security: max-age=31536000; includeSubDomains after verification.",
                        factors={"impact": 2, "exploitability": 1, "evidence_quality": 3},
                    )
                )
            else:
                match = re.search(r"max-age\s*=\s*(\d+)", hsts, re.IGNORECASE)
                if match and int(match.group(1)) < 31536000:
                    findings.append(
                        header_finding(
                            ctx,
                            endpoint=endpoint,
                            response=response,
                            key="security_header",
                            title="HSTS max-age is shorter than the recommended one year",
                            description=f"HSTS max-age is {match.group(1)} seconds, below the 31536000-second baseline.",
                            remediation="Increase HSTS max-age to at least 31536000 seconds.",
                            factors={"impact": 1, "exploitability": 1, "evidence_quality": 3},
                        )
                    )
    return findings


def check_cookie_flags(ctx: ScanContext) -> list:
    """Check HttpOnly and SameSite attributes on cookies."""
    seen: set[str] = set()
    findings: list = []
    for url in unique_urls(ctx):
        response = ctx.crawl.responses[url]
        for cookie in response.cookies:
            name = cookie.get("name", "")
            if not name:
                continue
            missing: list[str] = []
            if any(part in name.lower() for part in SESSION_COOKIE_NAMES) and not cookie.get("httponly"):
                missing.append("HttpOnly")
            if not cookie.get("samesite"):
                missing.append("SameSite")
            if not missing or name in seen:
                continue
            seen.add(name)
            findings.append(
                build_finding(
                    ctx,
                    module=MODULE,
                    key="cookie_flags",
                    endpoint=url,
                    title=f"Cookie '{name}' is missing {' and '.join(missing)}",
                    description=(
                        f"The Set-Cookie header for '{name}' lacks "
                        f"{', '.join(missing)}. This can increase exposure to script "
                        "access or cross-site request scenarios depending on context."
                    ),
                    detection_method="Set-Cookie attribute parsing from crawled responses.",
                    remediation=(
                        "Set HttpOnly on session cookies and an explicit SameSite=Lax or "
                        "Strict policy; set Secure for HTTPS-only cookies."
                    ),
                    confidence="High",
                    status="potential",
                    evidence=[
                        response_evidence(
                            response,
                            kind="cookie_flags",
                            rationale=f"Cookie attributes missing: {', '.join(missing)}.",
                            data={"cookie": cookie},
                        )
                    ],
                    http_status=response.status_code,
                    factors={"impact": 2, "exploitability": 1, "evidence_quality": 3},
                )
            )
    return findings


def check_directory_listing(ctx: ScanContext) -> list:
    """Detect directory listing pages among discovered endpoints."""
    findings: list = []
    for url in unique_urls(ctx):
        response = ctx.crawl.responses[url]
        if not DIRECTORY_LISTING.search(response.text):
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="directory_listing",
                endpoint=url,
                title="Directory listing appears to be enabled",
                description=(
                    "The response contains indicators of an auto-generated directory "
                    "index, which can expose files not intended to be public."
                ),
                detection_method="HTML pattern matching for directory index markers.",
                remediation="Disable directory indexes on the web server and serve an explicit index page.",
                confidence="High",
                status="potential",
                evidence=[
                    response_evidence(
                        response,
                        kind="directory_listing",
                        rationale="Directory-index markers present in response body.",
                    )
                ],
                http_status=response.status_code,
                factors={"impact": 2, "exploitability": 2, "evidence_quality": 3},
            )
        )
    return findings


def check_sensitive_files(ctx: ScanContext) -> list:
    """Probe configured configuration/backup paths for exposed content."""
    findings: list = []
    for path in ctx.config.sensitive_files[:60]:
        if ctx.requester.exhausted:
            break
        if not path.startswith("/"):
            path = "/" + path
        url = ctx.scope.canonicalize(urljoin(ctx.target_url, path))
        if not ctx.scope.in_scope(url):
            continue
        response = ctx.requester.get(url)
        if not response.ok or response.status_code != 200 or len(response.text.strip()) < 20:
            continue
        filename = path.rsplit("/", 1)[-1].lower()
        pattern = next(
            (value for key, value in SENSITIVE_CONTENT.items() if key in filename),
            None,
        )
        if pattern and not pattern.search(response.text):
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="sensitive_file",
                endpoint=url,
                title=f"Potentially exposed configuration/backup file: {path}",
                description=(
                    "A request to a common configuration or backup-file path returned "
                    "HTTP 200 with content consistent with a configuration artifact. "
                    "If genuine, this may reveal secrets or environment details."
                ),
                detection_method=(
                    "Configured sensitive-path probing with content-signature verification "
                    "to avoid false positives on soft-404 pages."
                ),
                remediation=(
                    "Remove the file from the web root, restrict access at the server "
                    "level, and rotate any credentials it contained."
                ),
                confidence="High" if pattern else "Medium",
                status="potential",
                evidence=[
                    response_evidence(
                        response,
                        kind="sensitive_file",
                        rationale="HTTP 200 with file-specific content signature.",
                        data={"path": path, "content_type": response.content_type},
                    )
                ],
                http_status=response.status_code,
                factors={"impact": 3, "exploitability": 2, "evidence_quality": 3},
            )
        )
    return findings


def check_verbose_banners(ctx: ScanContext) -> list:
    """Report version-bearing server banners as informational observations."""
    findings: list = []
    for endpoint, response in representative_responses(ctx):
        for header in ("Server", "X-Powered-By", "X-AspNet-Version"):
            value = response.headers.get(header) or response.headers.get(header.lower())
            if not value or not re.search(r"\d", value):
                continue
            findings.append(
                build_finding(
                    ctx,
                    module=MODULE,
                    key="verbose_banner",
                    endpoint=endpoint,
                    title=f"Verbose server banner exposed via {header}",
                    description=(
                        f"The {header} header discloses software/version information "
                        "that can assist targeted reconnaissance."
                    ),
                    detection_method="Response header inspection for version strings.",
                    remediation="Suppress or generalize version-disclosing response headers.",
                    confidence="High",
                    status="informational",
                    evidence=[
                        response_evidence(
                            response,
                            kind="verbose_banner",
                            rationale=f"{header} contains a version string.",
                            data={"header": header, "value": value},
                        )
                    ],
                    http_status=response.status_code,
                    factors={"impact": 1, "exploitability": 0, "evidence_quality": 3},
                )
            )
    return findings


def check_http_methods(ctx: ScanContext) -> list:
    """Use a single OPTIONS request to observe advertised HTTP methods."""
    if ctx.requester.exhausted:
        return []
    response = ctx.requester.options(ctx.target_url)
    if not response.ok:
        return []
    allow = response.headers.get("Allow") or response.headers.get("allow") or ""
    methods = {part.strip().upper() for part in allow.split(",") if part.strip()}
    risky = sorted(methods & {"TRACE", "PUT", "DELETE", "PATCH", "CONNECT"})
    if not risky:
        return []
    return [
        build_finding(
            ctx,
            module=MODULE,
            key="http_methods",
            endpoint=ctx.target_url,
            title=f"Potentially unsafe HTTP methods advertised: {', '.join(risky)}",
            description=(
                "The OPTIONS response advertises methods that are rarely required and "
                "can be dangerous if implemented without authorization. Only the "
                "safe OPTIONS method was used; no state-changing method was invoked."
            ),
            detection_method="Single in-scope OPTIONS request and Allow header parsing.",
            remediation="Disable unused HTTP methods at the web server or application layer.",
            confidence="Medium",
            status="potential",
            evidence=[
                response_evidence(
                    response,
                    kind="http_methods",
                    rationale="Allow header advertises potentially unsafe methods.",
                    data={"methods": sorted(methods)},
                )
            ],
            http_status=response.status_code,
            factors={"impact": 2, "exploitability": 1, "evidence_quality": 3},
        )
    ]
