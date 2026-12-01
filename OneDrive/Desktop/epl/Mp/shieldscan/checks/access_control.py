"""A01: safe checks for broken access control and exposed routes."""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit, parse_qsl

from shieldscan.checks.base import (
    ScanContext,
    body_similarity,
    build_finding,
    response_evidence,
    unique_urls,
)

MODULE = "access_control"

IDOR_PARAMETERS = {
    "id", "uid", "userid", "user_id", "account", "accountid", "account_id",
    "doc", "document", "document_id", "file", "fileid", "file_id", "record",
    "record_id", "order", "order_id", "invoice", "invoice_id", "profile",
    "profile_id", "customer", "customer_id", "attachment", "attachment_id",
}

SENSITIVE_ROUTE_MARKERS = (
    "/admin", "/administrator", "/manage", "/management", "/internal",
    "/private", "/dashboard", "/console", "/debug", "/actuator",
    "/phpmyadmin", "/wp-admin", "/api/users", "/api/v1/users",
)

ADMIN_CONTENT = re.compile(
    r"(admin(istrator)?\s+panel|administration|dashboard|manage\s+users|"
    r"user\s+management|phpMyAdmin|wp\s*dashboard|system\s+information|"
    r"actuator|application\s+env)",
    re.IGNORECASE,
)

LOGIN_CONTENT = re.compile(
    r"(<form[^>]*>|type=[\"']?password|\blogin\b|\bsign\s*in\b)",
    re.IGNORECASE,
)

USER_RECORD = re.compile(r"[\"']?(email|username|user_id)[\"']?\s*[:=]", re.IGNORECASE)


def run(ctx: ScanContext) -> list:
    """Run A01 checks and return findings."""
    findings = []
    findings.extend(check_forced_browsing(ctx))
    findings.extend(check_idor_parameters(ctx))
    findings.extend(check_configured_authorization(ctx))
    return findings


def check_forced_browsing(ctx: ScanContext) -> list:
    """Probe a configured list of potentially sensitive routes with GET."""
    findings = []
    seen: set[str] = set()
    for path in ctx.config.forced_paths[:60]:
        if ctx.requester.exhausted:
            ctx.progress("A01: request limit reached during forced browsing")
            break
        if not path.startswith("/"):
            path = "/" + path
        if path in seen:
            continue
        seen.add(path)
        url = ctx.scope.canonicalize(urljoin(ctx.target_url, path))
        if not ctx.scope.in_scope(url):
            continue
        response = ctx.requester.get(url)
        if not response.ok or response.status_code != 200:
            continue
        body = response.text
        if len(body.strip()) < 80:
            continue
        is_sensitive_route = any(path.lower().startswith(marker) for marker in SENSITIVE_ROUTE_MARKERS)
        if not is_sensitive_route:
            continue
        looks_like_login = bool(LOGIN_CONTENT.search(body)) and not ADMIN_CONTENT.search(body)
        looks_like_admin = bool(ADMIN_CONTENT.search(body))
        looks_like_user_api = (
            path.startswith("/api") and USER_RECORD.search(body) and len(body) > 120
        )
        if not (looks_like_admin or looks_like_user_api) or looks_like_login:
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="forced_browsing",
                endpoint=url,
                title=f"Potentially sensitive route publicly accessible: {urlsplit(url).path}",
                description=(
                    "An unauthenticated GET request to a sensitive administrative or "
                    "user-data route returned HTTP 200 with content associated with an "
                    "administrative interface or user records. This may indicate missing "
                    "authorization. Manual verification with an authorized account is "
                    "required because a 200 response alone does not prove access control "
                    "is broken."
                ),
                detection_method=(
                    "Forced browsing against the configured path list; response body and "
                    "page title inspected for administrative/user-data indicators and "
                    "login-page false-positive exclusion."
                ),
                remediation=(
                    "Enforce server-side authorization on every sensitive route, return "
                    "401/403 for unauthorized users, and remove administrative interfaces "
                    "from unauthenticated reachability."
                ),
                confidence="Medium",
                status="potential",
                evidence=[
                    response_evidence(
                        response,
                        kind="forced_browsing_response",
                        rationale=(
                            "HTTP 200 with administrative/user-data indicators and no "
                            "dominant login-page indicators."
                        ),
                        data={
                            "matched_indicators": sorted(
                                {match.group(0).lower() for match in ADMIN_CONTENT.finditer(body)}
                            )[:10],
                            "path": urlsplit(url).path,
                        },
                    )
                ],
                http_status=response.status_code,
                factors={"impact": 3, "exploitability": 2, "evidence_quality": 2},
            )
        )
        if len(findings) >= 10:
            break
    return findings


def check_idor_parameters(ctx: ScanContext) -> list:
    """Report object-reference parameters as observations, never as confirmed IDOR."""
    findings = []
    for url in unique_urls(ctx):
        params = [key.lower() for key, _ in parse_qsl(urlsplit(url).query, keep_blank_values=True)]
        matches = sorted({key for key in params if key in IDOR_PARAMETERS})
        if not matches:
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="idor_parameter",
                endpoint=url,
                title="Object reference parameters identified (manual IDOR review)",
                description=(
                    f"The endpoint accepts parameter(s) {', '.join(matches)} that may "
                    "reference application objects. No cross-account or cross-object "
                    "request was performed, so this is not evidence of IDOR."
                ),
                detection_method="Static analysis of discovered query parameter names.",
                remediation=(
                    "Verify that each object reference is authorized against the "
                    "authenticated user; prefer opaque, user-scoped identifiers."
                ),
                confidence="High",
                status="informational",
                evidence=[
                    {
                        "kind": "parameter_observation",
                        "request": {"method": "GET", "url": url},
                        "response": {},
                        "rationale": "Parameter names associated with direct object references.",
                        "data": {"parameters": matches},
                    }
                ],
                factors={"impact": 3, "exploitability": 0, "evidence_quality": 2},
            )
        )
        if len(findings) >= 15:
            break
    return findings


def check_configured_authorization(ctx: ScanContext) -> list:
    """Compare two explicitly configured test accounts on one test resource."""
    findings = []
    for check in ctx.config.authorization_checks:
        if not isinstance(check, dict):
            continue
        url = check.get("url")
        cookies_a = check.get("cookie_a")
        cookies_b = check.get("cookie_b")
        if not (url and isinstance(cookies_a, dict) and isinstance(cookies_b, dict)):
            ctx.progress("A01: skipped authorization pair without two configured cookies")
            continue
        try:
            absolute = ctx.scope.canonicalize(str(url))
        except Exception:
            continue
        if not ctx.scope.in_scope(absolute):
            continue
        first = ctx.requester.get(absolute, cookies={k: str(v) for k, v in cookies_a.items()})
        second = ctx.requester.get(absolute, cookies={k: str(v) for k, v in cookies_b.items()})
        if not (first.ok and second.ok):
            continue
        similarity = body_similarity(first.text, second.text)
        if first.status_code == 200 and second.status_code == 200 and similarity >= 0.85:
            findings.append(
                build_finding(
                    ctx,
                    module=MODULE,
                    key="authorization_pair",
                    endpoint=absolute,
                    title="Two configured accounts received equivalent access to a test resource",
                    description=(
                        "Two explicitly configured test accounts received HTTP 200 and "
                        "substantially similar response bodies for the same configured "
                        "authorization test resource. This is a potential authorization "
                        "gap; confirm that both accounts are supposed to have equal access."
                    ),
                    detection_method=(
                        "Controlled comparison of two GET requests using only test-account "
                        "cookies supplied in the scan configuration; body similarity "
                        "threshold 0.85."
                    ),
                    remediation=(
                        "Validate ownership/role on the server for every resource access "
                        "and correct any account or role that can read another user's data."
                    ),
                    confidence="Medium",
                    status="potential",
                    evidence=[
                        response_evidence(
                            first,
                            kind="account_a_response",
                            rationale="Configured account A response.",
                            data={"body_similarity": round(similarity, 3)},
                        ),
                        response_evidence(
                            second,
                            kind="account_b_response",
                            rationale="Configured account B response with similar body.",
                            data={"body_similarity": round(similarity, 3)},
                        ),
                    ],
                    http_status=second.status_code,
                    factors={"impact": 3, "exploitability": 2, "evidence_quality": 3},
                )
            )
    return findings
