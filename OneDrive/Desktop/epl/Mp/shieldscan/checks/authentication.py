"""A07: authentication observations with strict, explicitly enabled test limits."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urljoin, urlsplit

from shieldscan.checks.base import (
    ScanContext,
    body_similarity,
    build_finding,
    response_evidence,
    unique_urls,
)

MODULE = "authentication"

USERNAME_FIELDS = ("username", "user", "email", "login", "userid", "user_id", "uname")
SESSION_PARAMS = ("sessionid", "session_id", "sid", "phpsessid", "jsessionid", "asp.net_sessionid", "token")
LOCKOUT_MESSAGES = re.compile(r"(?i)(account locked|too many (failed )?attempts|temporarily locked|rate limit)")
USER_NOT_FOUND = re.compile(r"(?i)(user not found|unknown user|no such user|invalid username|account does not exist)")
PASSWORD_HINT = re.compile(
    r"(?i)password.{0,60}?(?:at least|minimum(?: of)?|must be)\s*(\d{1,2})\s*characters"
)


def run(ctx: ScanContext) -> list:
    """Run A07 checks and return findings."""
    findings: list = []
    findings.extend(check_login_forms(ctx))
    findings.extend(check_password_policy(ctx))
    findings.extend(check_session_identifiers(ctx))
    findings.extend(check_basic_auth_transport(ctx))
    findings.extend(check_username_enumeration(ctx))
    findings.extend(check_lockout_observation(ctx))
    return findings


def check_login_forms(ctx: ScanContext) -> list:
    """Record discovered login forms as informational observations."""
    findings: list = []
    for form in ctx.crawl.forms:
        if not form.is_login_form:
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="login_form",
                endpoint=form.url,
                title="Login form identified",
                description=(
                    "A form with a password field and a username-like field was "
                    "discovered. Authentication strength cannot be inferred from the "
                    "form alone."
                ),
                detection_method="HTML form field analysis from crawled pages.",
                remediation=(
                    "Ensure login endpoints use MFA-capable authentication, rate limiting, "
                    "generic failure messages and secure session cookies."
                ),
                confidence="High",
                status="informational",
                evidence=[
                    {
                        "kind": "login_form",
                        "request": {"method": form.method, "url": form.url},
                        "response": {},
                        "rationale": "Password and username-like fields observed in one form.",
                        "data": {
                            "action": form.action,
                            "fields": form.fields,
                        },
                    }
                ],
                factors={"impact": 1, "exploitability": 0, "evidence_quality": 3},
            )
        )
        if len(findings) >= 3:
            break
    return findings


def check_password_policy(ctx: ScanContext) -> list:
    """Report only directly observable weak password-length indicators."""
    findings: list = []
    for form in ctx.crawl.forms:
        short_fields = [
            field
            for field in form.fields
            if field["type"] == "password" and field.get("minlength")
            and str(field["minlength"]).isdigit() and int(field["minlength"]) < 8
        ]
        response = ctx.crawl.responses.get(form.url)
        hinted_lengths: list[int] = []
        if response:
            for match in PASSWORD_HINT.finditer(response.text):
                value = int(match.group(1))
                if value < 8:
                    hinted_lengths.append(value)
        if not short_fields and not hinted_lengths:
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="weak_password_policy",
                endpoint=form.url,
                title="Weak password length requirement observable",
                description=(
                    "A form advertises or enforces a password minimum shorter than 8 "
                    "characters. This is an observable policy indicator, not a test of "
                    "actual credential strength."
                ),
                detection_method="HTML minlength attribute and visible password-hint text analysis.",
                remediation=(
                    "Require long passwords (12+ characters where feasible), screen known "
                    "compromised passwords and offer MFA."
                ),
                confidence="Medium",
                status="potential",
                evidence=[
                    {
                        "kind": "password_policy",
                        "request": {"url": form.url},
                        "response": response.evidence(body_limit=800) if response else {},
                        "rationale": "Short minimum length visible in client-side markup/text.",
                        "data": {
                            "minlength_fields": short_fields,
                            "hinted_minimums": sorted(set(hinted_lengths)),
                        },
                    }
                ],
                factors={"impact": 2, "exploitability": 1, "evidence_quality": 2},
            )
        )
    return findings


def check_session_identifiers(ctx: ScanContext) -> list:
    """Detect session identifiers exposed in URLs."""
    findings: list = []
    for url in unique_urls(ctx):
        params = {key.lower(): value for key, value in parse_qsl(urlsplit(url).query, keep_blank_values=True)}
        matches = sorted(
            key for key, value in params.items()
            if (key in SESSION_PARAMS or "session" in key) and value
        )
        if not matches:
            continue
        findings.append(
            build_finding(
                ctx,
                module=MODULE,
                key="session_id_in_url",
                endpoint=url,
                title="Session identifier appears in URL",
                description=(
                    f"URL parameter(s) {', '.join(matches)} appear to carry session "
                    "identifiers. URLs are stored in browser history, proxy logs and "
                    "Referer headers. Values are not included in evidence."
                ),
                detection_method="Crawled URL query parameter name inspection (values excluded).",
                remediation="Transport session identifiers only in Secure, HttpOnly cookies.",
                confidence="Medium",
                status="potential",
                evidence=[
                    {
                        "kind": "session_parameter",
                        "request": {"method": "GET", "url": url},
                        "response": {},
                        "rationale": "Session-like parameter name with non-empty value.",
                        "data": {"parameters": matches},
                    }
                ],
                factors={"impact": 3, "exploitability": 2, "evidence_quality": 2},
            )
        )
    return findings


def check_basic_auth_transport(ctx: ScanContext) -> list:
    """Flag HTTP Basic authentication challenges over plaintext HTTP."""
    for endpoint, response in [
        (ctx.target_url, ctx.crawl.responses.get(ctx.scope.canonicalize(ctx.target_url)))
    ]:
        if not response or not response.ok:
            continue
        challenge = (
            response.headers.get("WWW-Authenticate")
            or response.headers.get("www-authenticate") or ""
        )
        if "basic" in challenge.lower() and endpoint.startswith("http://"):
            return [
                build_finding(
                    ctx,
                    module=MODULE,
                    key="basic_auth_http",
                    endpoint=endpoint,
                    title="HTTP Basic authentication challenge served over plaintext HTTP",
                    description=(
                        "Basic authentication credentials are only base64-encoded and "
                        "would be trivially recoverable when sent over HTTP."
                    ),
                    detection_method="WWW-Authenticate header inspection on plaintext endpoint.",
                    remediation="Require HTTPS before presenting any authentication challenge.",
                    confidence="High",
                    status="potential",
                    evidence=[
                        response_evidence(
                            response,
                            kind="basic_auth_header",
                            rationale="Basic challenge observed without TLS.",
                            data={"www_authenticate": challenge},
                        )
                    ],
                    http_status=response.status_code,
                    factors={"impact": 3, "exploitability": 2, "evidence_quality": 3},
                )
            ]
    return []


def check_username_enumeration(ctx: ScanContext) -> list:
    """Compare at most two explicitly configured, rate-limited authentication attempts."""
    config = ctx.config
    if not config.auth_testing_enabled or not config.nonexistent_username:
        return []
    login_forms = [form for form in ctx.crawl.forms if form.is_login_form]
    if not login_forms:
        return []
    form = login_forms[0]
    username_field = next(
        (field["name"] for field in form.fields if field["name"].lower() in USERNAME_FIELDS),
        None,
    )
    if not username_field:
        return []
    password_field = next(
        (field["name"] for field in form.fields if field["type"] == "password"), None
    )
    try:
        action = ctx.scope.canonicalize(urljoin(form.url, form.action))
    except Exception:
        return []
    if not ctx.scope.in_scope(action):
        return []

    dummy_password = "ShieldScanProbe-NotARealPassword"
    usernames = [config.test_username, config.nonexistent_username][: config.auth_attempt_limit]
    responses: list[tuple[str, Any]] = []
    for username in usernames:
        if ctx.requester.exhausted:
            break
        payload = {username_field: username}
        if password_field:
            payload[password_field] = dummy_password
        if form.method == "POST":
            response = ctx.requester.post(action, data=payload)
        else:
            response = ctx.requester.get(action, params=payload)
        responses.append((username, response))
    if len(responses) < 2 or not all(response.ok for _, response in responses):
        return []

    first, second = responses[0][1], responses[1][1]
    similarity = body_similarity(first.text, second.text)
    first_not_found = bool(USER_NOT_FOUND.search(first.text))
    second_not_found = bool(USER_NOT_FOUND.search(second.text))
    differentiated = (
        first.status_code != second.status_code
        or similarity < 0.75
        or first_not_found != second_not_found
    )
    evidence = [
        response_evidence(
            response,
            kind="enumeration_probe",
            rationale=(
                f"Controlled authentication probe {index + 1}/{len(responses)} using an "
                "explicitly configured test username. Password value is redacted."
            ),
            data={
                "username": username,
                "password": "********",
                "response_length": len(response.text),
                "body_similarity_to_first": round(similarity, 3),
            },
        )
        for index, (username, response) in enumerate(responses)
    ]
    if differentiated:
        return [
            build_finding(
                ctx,
                module=MODULE,
                key="username_enumeration",
                endpoint=action,
                title="Login responses differ between configured existing and nonexistent users",
                description=(
                    "Two controlled requests using explicitly configured test usernames "
                    "produced materially different responses. This may allow username "
                    "enumeration. Only two attempts were made against an owned test "
                    "environment; manual confirmation is required."
                ),
                detection_method=(
                    "Two rate-limited authentication requests with a fixed dummy password; "
                    "status, length, body similarity and message comparison."
                ),
                remediation=(
                    "Return identical generic failure messages and timings for unknown "
                    "users and wrong passwords; add per-account and per-IP rate limiting."
                ),
                confidence="Medium",
                status="potential",
                evidence=evidence,
                http_status=second.status_code,
                factors={"impact": 2, "exploitability": 2, "evidence_quality": 2},
            )
        ]
    return [
        build_finding(
            ctx,
            module=MODULE,
            key="username_enumeration",
            endpoint=action,
            title="No username-enumeration difference observed in limited controlled test",
            description=(
                "Two configured authentication probes produced similar responses. This "
                "is an observation only; two requests are insufficient to prove that "
                "enumeration or rate limiting is absent."
            ),
            detection_method="Two controlled, rate-limited authentication probes.",
            remediation="Continue to use generic authentication failure responses.",
            confidence="Low",
            status="informational",
            evidence=evidence,
            http_status=second.status_code,
            factors={"impact": 1, "exploitability": 0, "evidence_quality": 2},
        )
    ]


def check_lockout_observation(ctx: ScanContext) -> list:
    """Explicitly avoid claiming lockout is missing from a tiny sample."""
    if not ctx.config.auth_testing_enabled:
        return []
    return [
        build_finding(
            ctx,
            module=MODULE,
            key="lockout_observation",
            endpoint=ctx.target_url,
            title="Account lockout was not assessed (insufficient attempts by design)",
            description=(
                f"ShieldScan performed at most {ctx.config.auth_attempt_limit} controlled "
                "authentication attempts to respect safety limits. Insufficient attempts "
                "were made; no conclusion about account lockout, brute-force resistance "
                "or credential-stuffing protection can be drawn from this scan."
            ),
            detection_method="Safety-limit documentation; no lockout test performed.",
            remediation=(
                "Assess lockout and rate-limiting controls manually in the authorized "
                "environment using an agreed test plan."
            ),
            confidence="High",
            status="informational",
            evidence=[
                {
                    "kind": "limitations",
                    "request": {},
                    "response": {},
                    "rationale": "Attempt limit intentionally below any lockout threshold.",
                    "data": {"attempt_limit": ctx.config.auth_attempt_limit},
                }
            ],
            factors={"impact": 0, "exploitability": 0, "evidence_quality": 3},
        )
    ]
