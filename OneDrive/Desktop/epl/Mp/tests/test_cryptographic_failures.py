"""A02 cryptographic failure tests."""

from __future__ import annotations

import json

from shieldscan.checks import cryptographic_failures as crypto
from shieldscan.core.models import EndpointRecord
from shieldscan.core.requester import ResponseData


def test_plaintext_transport_positive(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = crypto.check_transport(ctx)
    assert len(findings) == 1
    assert findings[0].severity is not None
    assert "unencrypted HTTP" in findings[0].title


def test_plaintext_transport_negative_for_https_target(
    context_factory, vulnerable_url: str
) -> None:
    host = vulnerable_url.split("//")[1].rstrip("/")
    ctx = context_factory(f"https://{host}/")
    assert crypto.check_transport(ctx) == []


def test_sensitive_form_over_http(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    findings = crypto.check_sensitive_forms(ctx)
    assert findings
    assert "Credential form" in findings[0].title


def test_missing_secure_cookie_on_https(ctx_for_url) -> None:
    ctx = ctx_for_url("https://127.0.0.1:8443/")
    response = ResponseData(
        url="https://127.0.0.1:8443/",
        status_code=200,
        headers={"Set-Cookie": "session=abc; HttpOnly; Path=/"},
        cookies=[
            {
                "name": "session",
                "secure": False,
                "httponly": True,
                "samesite": "Lax",
                "raw": "session=abc; HttpOnly",
            }
        ],
        text="<html></html>",
    )
    ctx.crawl.endpoints.append(EndpointRecord(url=response.url, status_code=200))
    ctx.crawl.responses[response.url] = response
    findings = crypto.check_cookie_secure(ctx)
    assert len(findings) == 1
    assert "Secure" in findings[0].title


def test_secret_in_response_is_redacted(vulnerable_url: str, context_factory) -> None:
    ctx = context_factory(vulnerable_url)
    response = ctx.requester.get(f"{vulnerable_url}.env")
    assert "supersecretvalue" in response.text
    ctx.crawl.responses[ctx.target_url] = response
    findings = crypto.check_sensitive_responses(ctx)
    assert findings
    serialized = json.dumps([finding.model_dump(mode="json") for finding in findings])
    assert "supersecretvalue" not in serialized
    assert findings[0].evidence[0].data.get("redacted_match")


def test_negative_secret_detection_on_clean_response(ctx_for_url) -> None:
    ctx = ctx_for_url("http://127.0.0.1:9/")
    response = ResponseData(url=ctx.target_url, status_code=200, text="<html><body>Hello</body></html>")
    ctx.crawl.responses[ctx.target_url] = response
    assert crypto.check_sensitive_responses(ctx) == []
