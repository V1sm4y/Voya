"""A05 security misconfiguration tests."""

from __future__ import annotations

from shieldscan.checks import misconfiguration
from shieldscan.core.models import EndpointRecord
from shieldscan.core.requester import ResponseData


def test_missing_security_headers_positive(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = misconfiguration.check_security_headers(ctx)
    titles = [f.title for f in findings]
    assert any("Content-Security-Policy" in title for title in titles)
    assert any("Clickjacking" in title for title in titles)
    assert any("X-Content-Type-Options" in title for title in titles)


def test_missing_security_headers_negative(clean_url: str, context_factory) -> None:
    ctx = context_factory(clean_url)
    findings = misconfiguration.check_security_headers(ctx)
    assert findings == []


def test_weak_csp_detected(ctx_for_url) -> None:
    ctx = ctx_for_url("http://127.0.0.1:9/")
    response = ResponseData(
        url=ctx.target_url,
        status_code=200,
        headers={"Content-Security-Policy": "default-src *; script-src * 'unsafe-inline'"},
        text="<html></html>",
    )
    ctx.crawl.responses[ctx.target_url] = response
    findings = misconfiguration.check_security_headers(ctx)
    assert any(f.id.startswith("weak_csp-") for f in findings)


def test_cookie_flags(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = misconfiguration.check_cookie_flags(ctx)
    assert findings
    assert "HttpOnly" in findings[0].title and "SameSite" in findings[0].title


def test_directory_listing(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = misconfiguration.check_directory_listing(ctx)
    assert findings and "directory listing" in findings[0].title.lower()


def test_sensitive_files(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = misconfiguration.check_sensitive_files(ctx)
    titles = [f.title for f in findings]
    assert any(".env" in title for title in titles)
    assert any("config.php.bak" in title for title in titles)
    assert all(f.evidence for f in findings)


def test_verbose_banner_and_http_methods(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    banners = misconfiguration.check_verbose_banners(ctx)
    assert any("X-Powered-By" in finding.title for finding in banners)
    methods = misconfiguration.check_http_methods(ctx)
    assert methods and "TRACE" in methods[0].title
    assert "OPTIONS" in str(methods[0].evidence[0].request)


def test_malformed_soft_404_is_not_flagged(ctx_for_url) -> None:
    ctx = ctx_for_url("http://127.0.0.1:9/")
    ctx.config.sensitive_files = ["/.env"]
    response = ResponseData(
        url="http://127.0.0.1:9/.env",
        status_code=200,
        headers={"Content-Type": "text/html"},
        text="<html><title>Not found</title><body>Page not found</body></html>",
    )
    ctx.requester.get = lambda *args, **kwargs: response
    assert misconfiguration.check_sensitive_files(ctx) == []
