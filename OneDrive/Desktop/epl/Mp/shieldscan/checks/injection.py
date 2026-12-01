"""A03: non-destructive SQL injection and reflected XSS detection."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from shieldscan.checks.base import (
    ScanContext,
    body_similarity,
    build_finding,
    context_snippet,
    response_evidence,
    unique_urls,
)

MODULE = "injection"

SQL_ERRORS = (
    re.compile(r"(?i)you have an error in your sql syntax"),
    re.compile(r"(?i)warning:\s*mysql_"),
    re.compile(r"(?i)mysql_fetch_.*error"),
    re.compile(r"(?i)org\.postgresql\.util\.psql|postgres.*syntax error"),
    re.compile(r"(?i)sqlite3?\.OperationalError|near\s+\".*?\":\s*syntax error"),
    re.compile(r"(?i)ora-\d{5}|oracle error"),
    re.compile(r"(?i)unclosed quotation mark|incorrect syntax near"),
    re.compile(r"(?i)microsoft ole db provider for sql server"),
)

BASELINE_VALUE = "shieldscanbaseline"
SQL_PROBES = (
    ("apostrophe", "shieldscan'"),
    ("backslash", "shieldscan\\"),
    ("tautology", "shieldscan' AND '1'='1'"),
    ("contradiction", "shieldscan' AND '1'='2'"),
)

XSS_PROBES = (
    ("html_tag", "<shieldscan>shldxss</shieldscan>"),
    ("attribute", "shldxss\" shldattr=\""),
    ("single_quote", "shldxss'shldattr='"),
)

MAX_TARGETS = 10
MAX_PARAMS_PER_TARGET = 3
SKIP_INPUT_TYPES = {"submit", "button", "hidden", "file", "checkbox", "radio", "image"}


def run(ctx: ScanContext) -> list:
    """Run A03 checks and return findings."""
    findings: list = []
    targets = injection_targets(ctx)
    ctx.progress(f"A03: examining {len(targets)} injectable candidate endpoint(s)")
    findings.extend(check_sql_injection(ctx, targets))
    findings.extend(check_reflected_xss(ctx, targets))
    return findings


def replace_param(url: str, name: str, value: str) -> str:
    """Replace one query parameter value while preserving all others."""
    parts = urlsplit(url)
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    updated: list[tuple[str, str]] = []
    replaced = False
    for key, val in pairs:
        if key == name and not replaced:
            updated.append((key, value))
            replaced = True
        else:
            updated.append((key, val))
    if not replaced:
        updated.append((name, value))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(updated, doseq=True), ""))


def add_param(url: str, name: str, value: str) -> str:
    """Append or replace a query parameter."""
    parts = urlsplit(url)
    pairs = [
        (key, value if key == name else val)
        for key, val in parse_qsl(parts.query, keep_blank_values=True)
    ]
    if not any(key == name for key, _ in pairs):
        pairs.append((name, value))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(pairs, doseq=True), ""))


def injection_targets(ctx: ScanContext) -> list[tuple[str, list[str]]]:
    """Build candidate URLs from discovered query strings and safe GET forms."""
    targets: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for url in sorted(unique_urls(ctx)):
        names = [key for key, _ in parse_qsl(urlsplit(url).query, keep_blank_values=True)]
        if not names:
            continue
        names = list(dict.fromkeys(names))[:MAX_PARAMS_PER_TARGET]
        if url not in seen:
            seen.add(url)
            targets.append((url, names))
        if len(targets) >= MAX_TARGETS:
            return targets

    for form in ctx.crawl.forms:
        if form.method != "GET" or form.has_password_field:
            continue
        try:
            action = ctx.scope.canonicalize(urljoin(form.url, form.action))
        except Exception:
            continue
        names = [
            field["name"]
            for field in form.fields
            if field["type"] not in SKIP_INPUT_TYPES
        ][:MAX_PARAMS_PER_TARGET]
        if not names:
            continue
        synthetic = action
        for name in names:
            synthetic = add_param(synthetic, name, BASELINE_VALUE)
        if synthetic not in seen:
            seen.add(synthetic)
            targets.append((synthetic, names))
        if len(targets) >= MAX_TARGETS:
            break
    return targets


def sql_errors(text: str) -> list[str]:
    """Return SQL error signatures found in a response body."""
    return [pattern.pattern for pattern in SQL_ERRORS if pattern.search(text)]


def check_sql_injection(
    ctx: ScanContext, targets: list[tuple[str, list[str]]]
) -> list:
    """Compare benign SQL-shaped probes with an unmodified baseline response."""
    findings: list = []
    for url, names in targets:
        baseline_response = ctx.crawl.responses.get(url)
        if not baseline_response or not baseline_response.ok:
            baseline_response = ctx.requester.get(url)
        if not baseline_response.ok:
            continue
        baseline_errors = set(sql_errors(baseline_response.text))
        for name in names:
            if ctx.requester.exhausted:
                break
            evidence_items: list = []
            conflicts: list[tuple[str, str, float]] = []
            for label, payload in SQL_PROBES:
                if ctx.requester.exhausted:
                    break
                probe_url = replace_param(url, name, payload)
                probe = ctx.requester.get(probe_url)
                if not probe.ok:
                    continue
                new_errors = sorted(set(sql_errors(probe.text)) - baseline_errors)
                if new_errors:
                    evidence_items.append(
                        response_evidence(
                            probe,
                            kind="sql_error_probe",
                            rationale=(
                                f"Benign {label} probe produced database error signature(s) "
                                "absent from the baseline."
                            ),
                            data={
                                "parameter": name,
                                "probe_label": label,
                                "error_signatures": new_errors,
                                "excerpt": context_snippet(probe.text, new_errors[0][:40]),
                            },
                        )
                    )
                    break
                similarity = body_similarity(baseline_response.text, probe.text)
                if (
                    baseline_response.status_code == probe.status_code == 200
                    and similarity < 0.80
                    and abs(len(baseline_response.text) - len(probe.text)) > 80
                    and payload not in probe.text
                ):
                    conflicts.append((label, probe_url, similarity))
            if evidence_items:
                findings.append(
                    build_finding(
                        ctx,
                        module=MODULE,
                        key="sql_error",
                        endpoint=url,
                        title=f"Potential SQL injection (error-based) in parameter '{name}'",
                        description=(
                            "A harmless probe string caused database error text to appear "
                            "that was not present in the baseline response. This strongly "
                            "suggests unsafely constructed SQL. No exploitation or data "
                            "extraction was performed."
                        ),
                        detection_method=(
                            "Baseline comparison with four benign, non-destructive string "
                            "probes; database error signature matching."
                        ),
                        remediation=(
                            "Use parameterized queries/prepared statements for all SQL, "
                            "validate input types, and suppress database error details in "
                            "production responses."
                        ),
                        confidence="High",
                        status="potential",
                        evidence=[
                            response_evidence(
                                baseline_response,
                                kind="sql_baseline",
                                rationale="Unmodified request used as the comparison baseline.",
                                data={"parameter": name},
                            ),
                            *evidence_items,
                        ],
                        http_status=baseline_response.status_code,
                        factors={"impact": 3, "exploitability": 3, "evidence_quality": 3},
                    )
                )
                continue
            if len(conflicts) >= 2:
                label, probe_url, similarity = conflicts[0]
                probe = ctx.crawl.responses.get(probe_url)
                if probe is None:
                    probe = ctx.requester.get(probe_url)
                findings.append(
                    build_finding(
                        ctx,
                        module=MODULE,
                        key="sql_differential",
                        endpoint=url,
                        title=f"Response differential on SQL-shaped probe in parameter '{name}'",
                        description=(
                            "Two benign boolean-shaped probes changed the response body "
                            "structure relative to baseline without producing errors or "
                            "simple input reflection. This can indicate SQL query "
                            "influence and requires manual confirmation."
                        ),
                        detection_method=(
                            "Controlled benign tautology/contradiction probes with "
                            "normalized body similarity comparison."
                        ),
                        remediation=(
                            "Replace string-built SQL with parameterized queries and "
                            "confirm the parameter is not used in query construction."
                        ),
                        confidence="Low",
                        status="potential",
                        evidence=[
                            response_evidence(
                                baseline_response,
                                kind="sql_baseline",
                                rationale="Unmodified baseline response.",
                                data={"parameter": name},
                            ),
                            response_evidence(
                                probe,
                                kind="sql_differential_probe",
                                rationale=f"Probe '{label}' changed response structure.",
                                data={
                                    "parameter": name,
                                    "similarity": round(similarity, 3),
                                    "baseline_length": len(baseline_response.text),
                                    "probe_length": len(probe.text),
                                },
                            ),
                        ],
                        http_status=probe.status_code,
                        factors={"impact": 3, "exploitability": 2, "evidence_quality": 1},
                    )
                )
    return findings


def reflection_context(body: str, probe: str) -> str:
    """Classify where an unescaped probe appeared in the response document."""
    index = body.find(probe)
    if index < 0:
        return "none"
    before = body[:index].lower()
    script_open = before.rfind("<script")
    script_close = before.rfind("</script")
    style_open = before.rfind("<style")
    style_close = before.rfind("</style")
    if script_open > script_close:
        return "script"
    if style_open > style_close:
        return "style"
    if "shldattr=" in probe or "'shldattr='" in probe:
        return "attribute"
    if "<shieldscan>" in probe:
        return "html"
    return "text"


def check_reflected_xss(ctx: ScanContext, targets: list[tuple[str, list[str]]]) -> list:
    """Detect unescaped reflection of inert markers in response contexts."""
    findings: list = []
    for url, names in targets:
        baseline = ctx.crawl.responses.get(url)
        if not baseline or not baseline.ok:
            baseline = ctx.requester.get(url)
        if not baseline.ok:
            continue
        for name in names:
            if ctx.requester.exhausted:
                break
            detected = False
            for label, probe in XSS_PROBES:
                if ctx.requester.exhausted:
                    break
                probe_url = replace_param(url, name, probe)
                response = ctx.requester.get(probe_url)
                if not response.ok:
                    continue
                if probe in baseline.text:
                    continue
                raw_present = probe in response.text
                escaped_present = (
                    probe.replace("<", "&lt;").replace(">", "&gt;") in response.text
                )
                if not raw_present:
                    continue
                context = reflection_context(response.text, probe)
                if context == "none":
                    continue
                escaped_note = " Both raw and escaped forms appeared." if escaped_present else ""
                findings.append(
                    build_finding(
                        ctx,
                        module=MODULE,
                        key=(
                            "xss_script" if context == "script"
                            else "xss_attribute" if context in {"attribute", "style"}
                            else "xss_html"
                        ),
                        endpoint=url,
                        title=f"Unescaped input reflection in {context} context (parameter '{name}')",
                        description=(
                            "An inert marker supplied through a query parameter was "
                            "reflected verbatim in the HTML response. Depending on the "
                            "exact output context, this may permit script injection. No "
                            "JavaScript was executed and no executable payload was sent."
                            + escaped_note
                        ),
                        detection_method=(
                            "Context-aware reflection analysis with inert custom tags and "
                            "quote/attribute markers; escaped-only reflection is not reported."
                        ),
                        remediation=(
                            "Apply context-appropriate output encoding on every reflection "
                            "point, prefer templating auto-escaping, and enforce a strict CSP."
                        ),
                        confidence="High" if context in {"html", "script"} else "Medium",
                        status="potential",
                        evidence=[
                            response_evidence(
                                response,
                                kind="xss_reflection",
                                rationale=(
                                    f"Unescaped marker reflected in {context} context for "
                                    f"parameter '{name}'."
                                ),
                                data={
                                    "parameter": name,
                                    "probe_label": label,
                                    "probe": probe,
                                    "context": context,
                                    "excerpt": context_snippet(response.text, probe),
                                },
                            )
                        ],
                        http_status=response.status_code,
                        factors={
                            "impact": 3,
                            "exploitability": 2 if context == "html" else 3,
                            "evidence_quality": 3,
                        },
                    )
                )
                detected = True
                break
            if detected:
                continue
    return findings
