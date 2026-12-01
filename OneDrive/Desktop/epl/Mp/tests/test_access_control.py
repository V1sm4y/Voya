"""A01 broken access control tests."""

from __future__ import annotations

from shieldscan.checks import access_control


def test_forced_browsing_positive(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = access_control.run(ctx)
    admin_findings = [f for f in findings if f.id.startswith("forced_browsing-")]
    assert admin_findings
    assert any("/admin" in f.endpoint for f in admin_findings)
    assert all(f.status.value == "potential" for f in admin_findings)
    assert all(f.evidence for f in admin_findings)


def test_forced_browsing_negative_on_clean_site(clean_url: str, context_factory) -> None:
    ctx = context_factory(clean_url)
    findings = access_control.check_forced_browsing(ctx)
    assert findings == []


def test_login_page_is_not_flagged_as_admin(ctx_for_url) -> None:
    from shieldscan.core.requester import ResponseData

    ctx = ctx_for_url("http://127.0.0.1:9/", crawl=False)
    response = ResponseData(
        url="http://127.0.0.1:9/admin",
        status_code=200,
        headers={"Content-Type": "text/html"},
        text="<html><title>Login</title><body><form><input type='password'></form></body></html>",
    )
    ctx.requester.get = lambda *args, **kwargs: response
    assert access_control.check_forced_browsing(ctx) == []


def test_idor_parameters_are_informational_only(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = access_control.check_idor_parameters(ctx)
    assert findings
    assert all(f.status.value == "informational" for f in findings)
    assert "not evidence of IDOR" in findings[0].description


def test_configured_authorization_pair(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(
        vulnerable_url,
        authorization_checks=[
            {
                "url": f"{vulnerable_url}admin",
                "cookie_a": {"session": "ownedUserA"},
                "cookie_b": {"session": "ownedUserB"},
            }
        ],
    )
    findings = access_control.check_configured_authorization(ctx)
    assert len(findings) == 1
    assert findings[0].status.value == "potential"
    assert "configured test accounts" in findings[0].description


def test_authorization_pair_skipped_without_config(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    assert access_control.check_configured_authorization(ctx) == []
