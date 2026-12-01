"""Rate-limited, scope-enforcing HTTP client with manual redirect handling."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit

import requests

from shieldscan.core.models import ScanConfig
from shieldscan.core.scope import Scope

SECRET_ASSIGNMENT = re.compile(
    r"(?i)((?:password|passwd|secret|token|api[_-]?key)\w*\s*[:=]\s*[\"']?)([A-Za-z0-9_.\-]{8,})"
)
KEY_LIKE = re.compile(r"\b(AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{35}|sk_live_[0-9A-Za-z]{16,})\b")
JWT_LIKE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")


def sanitize_excerpt(text: str) -> str:
    """Mask obvious secret values before a response body is stored as evidence."""
    text = SECRET_ASSIGNMENT.sub(r"\1********", text)
    text = KEY_LIKE.sub("********", text)
    return JWT_LIKE.sub("********", text)


@dataclass
class ResponseData:
    """Normalized response plus the metadata needed for finding evidence."""

    url: str
    method: str = "GET"
    status_code: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    cookies: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    elapsed_ms: float = 0.0
    content_type: str = ""
    request_headers: dict[str, str] = field(default_factory=dict)
    request_body: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    redirect_blocked_to: str = ""
    error: str = ""
    blocked: bool = False

    @property
    def ok(self) -> bool:
        return self.status_code is not None and not self.error and not self.blocked

    @property
    def is_html(self) -> bool:
        return "html" in self.content_type.lower() or not self.content_type

    def evidence(self, body_limit: int = 2400) -> dict[str, Any]:
        """Return a JSON-serializable, size-bounded evidence representation."""
        return {
            "url": self.url,
            "method": self.method,
            "status_code": self.status_code,
            "headers": dict(self.headers),
            "cookies": list(self.cookies),
            "response_excerpt": sanitize_excerpt(self.text[:body_limit]),
            "response_length": len(self.text),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "error": self.error,
            "redirect_blocked_to": self.redirect_blocked_to,
            "history": list(self.history),
        }


def parse_set_cookies(values: list[str]) -> list[dict[str, Any]]:
    """Parse Set-Cookie headers into attribute dictionaries."""
    cookies: list[dict[str, Any]] = []
    for value in values:
        jar: SimpleCookie = SimpleCookie()
        try:
            jar.load(value)
        except Exception:
            cookies.append(
                {"raw": value[:300], "name": "", "secure": False, "httponly": False}
            )
            continue
        for name, morsel in jar.items():
            cookies.append(
                {
                    "name": name,
                    "value_length": len(morsel.value or ""),
                    "secure": bool(morsel.get("secure")),
                    "httponly": bool(morsel.get("httponly")),
                    "samesite": (morsel.get("samesite") or "").lower() or None,
                    "path": morsel.get("path"),
                    "domain": morsel.get("domain"),
                    "max_age": morsel.get("max-age"),
                    "raw": value[:300],
                }
            )
    return cookies


class SafeRequester:
    """HTTP client that cannot leave scope and respects configured limits."""

    SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

    def __init__(self, scope: Scope, config: ScanConfig) -> None:
        self.scope = scope
        self.config = config
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": config.user_agent, "Accept": "*/*"}
        )
        self.request_count = 0
        self.request_log: list[dict[str, Any]] = []
        self._last_request_at = 0.0

    @property
    def exhausted(self) -> bool:
        return self.request_count >= self.config.max_requests

    def _throttle(self) -> None:
        wait = self.config.request_delay - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)

    def request(
        self,
        url: str,
        method: str = "GET",
        *,
        params: dict[str, Any] | None = None,
        cookies: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
        allow_redirects: bool | None = None,
    ) -> ResponseData:
        """Perform one in-scope request. Never raises for network failures."""
        method = method.upper()
        if method not in self.SAFE_METHODS and method != "POST":
            return ResponseData(
                url=url, method=method, error="method_not_allowed", blocked=True
            )
        if method == "POST" and data is None:
            return ResponseData(
                url=url, method=method, error="post_requires_explicit_data", blocked=True
            )
        try:
            normalized = self.scope.canonicalize(url)
        except Exception as exc:
            return ResponseData(url=url, method=method, error=f"invalid_url: {exc}", blocked=True)

        if not self.scope.in_scope(normalized):
            return ResponseData(
                url=normalized, method=method, error="out_of_scope_blocked", blocked=True
            )
        if self.exhausted:
            return ResponseData(
                url=normalized, method=method, error="request_limit_reached", blocked=True
            )
        if params:
            separator = "&" if "?" in normalized else "?"
            normalized = f"{normalized}{separator}{urlencode(params, doseq=True)}"

        follow = self.config.follow_internal_redirects if allow_redirects is None else allow_redirects
        history: list[dict[str, Any]] = []
        current = normalized
        for hop in range(self.config.max_redirects + 1):
            result = self._send(current, method, cookies, headers, data)
            result.history = list(history)
            if result.status_code in {301, 302, 303, 307, 308} and result.headers.get("Location"):
                location = urljoin(current, result.headers["Location"])
                if not follow:
                    result.redirect_blocked_to = location
                    break
                if not self.scope.in_scope(location):
                    result.redirect_blocked_to = location
                    break
                if hop == self.config.max_redirects:
                    result.redirect_blocked_to = location
                    break
                history.append(
                    {
                        "from": current,
                        "to": location,
                        "status_code": result.status_code,
                    }
                )
                current = self.scope.canonicalize(location)
                continue
            break
        return result

    def _send(
        self,
        url: str,
        method: str,
        cookies: dict[str, str] | None,
        headers: dict[str, str] | None,
        data: dict[str, str] | None,
    ) -> ResponseData:
        self._throttle()
        self.request_count += 1
        started = time.monotonic()
        try:
            response = self.session.request(
                method,
                url,
                timeout=self.config.timeout,
                allow_redirects=False,
                cookies=cookies,
                headers=headers,
                data=data,
                verify=True,
            )
            elapsed = (time.monotonic() - started) * 1000
            result = ResponseData(
                url=url,
                method=method,
                status_code=response.status_code,
                headers={k: v for k, v in response.headers.items()},
                cookies=parse_set_cookies(response.raw.headers.getlist("Set-Cookie")),
                text=response.text[:2_000_000],
                elapsed_ms=elapsed,
                content_type=response.headers.get("Content-Type", ""),
                request_headers=dict(response.request.headers),
                request_body=data and urlencode_safe(data) or "",
            )
        except requests.exceptions.RequestException as exc:
            result = ResponseData(
                url=url,
                method=method,
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
                elapsed_ms=(time.monotonic() - started) * 1000,
            )
        finally:
            self._last_request_at = time.monotonic()
        self.request_log.append(
            {
                "method": method,
                "url": url,
                "status_code": result.status_code,
                "error": result.error,
                "timestamp": time.time(),
            }
        )
        return result

    def get(self, url: str, **kwargs: Any) -> ResponseData:
        """Issue an in-scope GET request."""
        return self.request(url, "GET", **kwargs)

    def options(self, url: str, **kwargs: Any) -> ResponseData:
        """Issue an in-scope OPTIONS request (safe method discovery)."""
        return self.request(url, "OPTIONS", **kwargs)

    def head(self, url: str, **kwargs: Any) -> ResponseData:
        """Issue an in-scope HEAD request."""
        return self.request(url, "HEAD", **kwargs)

    def post(self, url: str, data: dict[str, str], **kwargs: Any) -> ResponseData:
        """Issue an in-scope POST request with explicit form data only."""
        return self.request(url, "POST", data=data, **kwargs)


def urlencode_safe(data: dict[str, str]) -> str:
    """Render request body for evidence without modifying the payload."""
    return urlencode(data)[:1000]


def query_params(url: str) -> list[str]:
    """Return query parameter names in order of appearance."""
    return [key for key, _ in parse_qsl(urlsplit(url).query, keep_blank_values=True)]
