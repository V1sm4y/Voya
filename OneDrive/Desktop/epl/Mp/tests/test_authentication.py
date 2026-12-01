"""A07 authentication tests with controlled, explicitly enabled checks."""

from __future__ import annotations

from shieldscan.checks import authentication
from shieldscan.core.requester import ResponseData


def test_login_form_and_weak_password_policy(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    login_findings = authentication.check_login_forms(ctx)
    assert login_findings and login_findings[0].status.value == "informational"
    policy = authentication.check_password_policy(ctx)
    assert policy and policy[0].status.value == "potential"


def test_session_identifier_in_url(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = authentication.check_session_identifiers(ctx)
    assert findings
    assert "session" in findings[0].title.lower()


def test_username_enumeration_positive(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(
        vulnerable_url,
        auth_testing_enabled=True,
        test_username="knownuser",
        test_password="OwnedTestPassword123",
        nonexistent_username="definitelynotrealuser",
        auth_attempt_limit=2,
    )
    findings = authentication.check_username_enumeration(ctx)
    assert len(findings) == 1
    assert findings[0].status.value == "potential"
    assert "********" in str(findings[0].evidence[0].data)
    assert ctx.requester.request_count <= 2 + len(ctx.crawl.endpoints)


def test_username_enumeration_disabled_without_credentials(
    vulnerable_url: str, context_factory
) -> None:
    ctx = context_factory(vulnerable_url)
    assert authentication.check_username_enumeration(ctx) == []


def test_enumeration_negative_when_no_login_form(clean_url: str, context_factory) -> None:
    ctx = context_factory(
        clean_url,
        auth_testing_enabled=True,
        test_username="knownuser",
        test_password="OwnedTestPassword123",
        nonexistent_username="definitelynotrealuser",
    )
    assert authentication.check_username_enumeration(ctx) == []


def test_lockout_is_only_an_observation(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(
        vulnerable_url,
        auth_testing_enabled=True,
        test_username="knownuser",
        test_password="OwnedTestPassword123",
    )
    findings = authentication.check_lockout_observation(ctx)
    assert len(findings) == 1
    assert findings[0].status.value == "informational"
    assert "insufficient" in findings[0].description.lower()


def test_basic_auth_over_http_flagged(ctx_for_url) -> None:
    ctx = ctx_for_url("http://127.0.0.1:9/")
    response = ResponseData(
        url=ctx.target_url,
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="lab"'},
        text="Unauthorized",
    )
    ctx.crawl.responses[ctx.target_url] = response
    findings = authentication.check_basic_auth_transport(ctx)
    assert len(findings) == 1
    assert "Basic" in findings[0].title
