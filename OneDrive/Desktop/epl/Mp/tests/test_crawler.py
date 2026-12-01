"""Crawler, scope and requester tests."""

from __future__ import annotations

import pytest

from shieldscan.core.requester import query_params
from shieldscan.core.scope import Scope, ScopeError
from tests.conftest import titles


def test_scope_normalizes_and_restricts() -> None:
    scope = Scope("http://127.0.0.1:5000")
    assert scope.host == "127.0.0.1"
    assert scope.port == 5000
    assert scope.canonicalize("http://127.0.0.1:5000") == "http://127.0.0.1:5000/"
    assert scope.canonicalize("http://127.0.0.1:5000/?b=2#frag") == "http://127.0.0.1:5000/?b=2"
    assert scope.in_scope("http://127.0.0.1:5000/admin")
    assert not scope.in_scope("http://example.com/admin")
    assert not scope.in_scope("http://127.0.0.1:5001/admin")


def test_scope_rejects_bad_targets() -> None:
    for target in ("ftp://localhost/", "javascript:alert(1)", "http://user:pass@localhost/"):
        with pytest.raises(ScopeError):
            Scope(target)


def test_crawler_discovers_links_and_forms(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    urls = {point.url for point in ctx.crawl.endpoints}
    assert any("/search" in url for url in urls)
    assert any("/admin" in url for url in urls)
    assert any(form.is_login_form for form in ctx.crawl.forms)
    assert len(urls) == len(ctx.crawl.endpoints)


def test_redirect_outside_scope_is_blocked(vulnerable_url: str, config_factory) -> None:
    config = config_factory(vulnerable_url)
    scope = Scope(config.target_url)
    from shieldscan.core.requester import SafeRequester

    requester = SafeRequester(scope, config)
    response = requester.get(f"{vulnerable_url}redirect-out")
    assert response.status_code == 302
    assert "example.com" in response.redirect_blocked_to
    assert len(requester.request_log) == 1


def test_internal_redirect_followed_with_history(vulnerable_url: str, config_factory) -> None:
    config = config_factory(vulnerable_url)
    scope = Scope(config.target_url)
    from shieldscan.core.requester import SafeRequester

    requester = SafeRequester(scope, config)
    response = requester.get(f"{vulnerable_url}redirect-internal")
    assert response.status_code == 200
    assert len(response.history) == 1


def test_timeout_and_request_limits(vulnerable_url: str, config_factory) -> None:
    from shieldscan.core.requester import SafeRequester

    scope = Scope(vulnerable_url)
    config = config_factory(vulnerable_url, timeout=0.05, max_requests=1)
    requester = SafeRequester(scope, config)
    first = requester.get(f"{vulnerable_url}slow")
    assert first.error
    second = requester.get(vulnerable_url)
    assert second.error == "request_limit_reached"


def test_malformed_and_out_of_scope_requests_never_sent(vulnerable_url: str, config_factory) -> None:
    from shieldscan.core.requester import SafeRequester

    scope = Scope(vulnerable_url)
    requester = SafeRequester(scope, config_factory(vulnerable_url))
    bad = requester.get("javascript:alert(1)")
    external = requester.get("http://example.com/")
    method = requester.request(vulnerable_url, method="DELETE")
    assert bad.blocked and external.blocked and method.blocked
    assert requester.request_count == 0
    assert query_params(f"{vulnerable_url}search?q=one&q=two") == ["q", "q"]


def test_clean_site_crawl_has_no_external_urls(clean_url: str, context_factory) -> None:
    ctx = context_factory(clean_url)
    assert ctx.crawl.endpoints
    assert all(ctx.scope.in_scope(point.url) for point in ctx.crawl.endpoints)
    assert "Clean Lab" in titles(ctx.crawl.endpoints)
