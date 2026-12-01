"""A03 injection tests, including false-positive and payload-safety checks."""

from __future__ import annotations

from shieldscan.checks import injection
from shieldscan.core.requester import ResponseData


def test_sql_error_detection_positive(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = injection.check_sql_injection(ctx, injection.injection_targets(ctx))
    matches = [f for f in findings if f.id.startswith("sql_error-")]
    assert matches
    assert any("id" in f.title for f in matches)
    assert all(f.confidence.value == "High" for f in matches)


def test_reflected_xss_detection_positive(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = injection.check_reflected_xss(ctx, injection.injection_targets(ctx))
    assert findings
    assert any("html context" in f.title for f in findings)
    assert all(f.status.value == "potential" for f in findings)
    assert all(f.evidence for f in findings)


def test_escaped_reflection_is_not_reported(clean_url: str, context_factory) -> None:
    ctx = context_factory(clean_url)
    url = f"{clean_url}safe?q=safe"
    response = ctx.requester.get(url)
    ctx.crawl.responses[url] = response
    findings = injection.check_reflected_xss(ctx, [(url, ["q"])])
    assert findings == []


def test_sql_error_helper_handles_malformed_bodies() -> None:
    assert injection.sql_errors("") == []
    assert injection.sql_errors("<html></html>") == []
    assert injection.sql_errors("You have an error in your SQL syntax")


def test_probes_are_non_destructive() -> None:
    destructive = ("drop ", "delete ", "insert ", "update ", "truncate ", "<script", "onerror=")
    for _, payload in (*injection.SQL_PROBES, *injection.XSS_PROBES):
        normalized = payload.lower()
        assert not any(token in normalized for token in destructive)


def test_reflection_context_classification() -> None:
    assert injection.reflection_context("<p><shieldscan>x</shieldscan></p>", "<shieldscan>x</shieldscan>") == "html"
    assert injection.reflection_context('<script>var x="shldxss";</script>', "shldxss") == "script"
    assert injection.reflection_context("<p>&lt;shieldscan&gt;</p>", "<shieldscan>") == "none"


def test_injection_module_skips_unreachable_urls(ctx_for_url) -> None:
    ctx = ctx_for_url("http://127.0.0.1:9/")
    findings = injection.run(ctx)
    assert findings == []
