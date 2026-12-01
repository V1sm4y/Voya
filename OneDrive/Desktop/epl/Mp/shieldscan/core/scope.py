"""URL normalization and strict single-host scope enforcement.

The crawler and every check ask :class:`Scope` before issuing a request. Scope
comparison is based on host and effective port; both http and https are allowed
for that host so that transport-security checks can inspect the http variant.
Redirects are never followed implicitly.
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit


class ScopeError(ValueError):
    """Raised when a target URL cannot be safely interpreted."""


@dataclass(frozen=True)
class Scope:
    """Authorized target scope."""

    target_url: str
    allow_private: bool = True

    def __post_init__(self) -> None:
        parsed = self._parse(self.target_url)
        normalized = self.canonicalize(self.target_url)
        object.__setattr__(self, "target_url", normalized)
        object.__setattr__(self, "scheme", parsed.scheme)
        object.__setattr__(self, "host", parsed.hostname or "")
        object.__setattr__(self, "port", self._effective_port(parsed))
        if not self.host:
            raise ScopeError("Target URL must contain a hostname")
        if not self.allow_private and not self.is_public_host(self.host):
            raise ScopeError("Private/loopback targets are disabled in this configuration")

    scheme: str = ""
    host: str = ""
    port: int = 0

    @staticmethod
    def _parse(url: str) -> object:
        if not isinstance(url, str) or not url.strip():
            raise ScopeError("Target URL is required")
        try:
            parsed = urlsplit(url.strip())
        except ValueError as exc:
            raise ScopeError(f"Malformed URL: {exc}") from exc
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ScopeError("Only http and https URLs are supported")
        if not parsed.hostname:
            raise ScopeError("Target URL must contain a hostname")
        if parsed.username or parsed.password:
            raise ScopeError("Credentials embedded in URLs are not allowed")
        return parsed

    @staticmethod
    def _effective_port(parsed: object) -> int:
        port = getattr(parsed, "port", None)
        if port is not None:
            if not 1 <= port <= 65535:
                raise ScopeError("Port must be between 1 and 65535")
            return port
        return 443 if getattr(parsed, "scheme", "").lower() == "https" else 80

    def canonicalize(self, url: str, base: str | None = None) -> str:
        """Return a normalized absolute URL without fragment."""
        try:
            joined = urljoin(base or self.target_url, url.strip())
            parsed = urlsplit(joined)
        except (ValueError, AttributeError) as exc:
            raise ScopeError(f"Cannot normalize URL {url!r}: {exc}") from exc
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ScopeError(f"Unsupported or relative URL: {url!r}")
        if parsed.username or parsed.password:
            raise ScopeError("Credentials embedded in URLs are not allowed")
        host = parsed.hostname.lower().rstrip(".")
        port = self._effective_port(parsed)
        default_port = 443 if parsed.scheme.lower() == "https" else 80
        netloc = host if port == default_port else f"{host}:{port}"
        query = urlencode(
            parse_qsl(parsed.query, keep_blank_values=True), doseq=True
        )
        path = parsed.path or "/"
        return urlunsplit((parsed.scheme.lower(), netloc, path, query, ""))

    def in_scope(self, url: str) -> bool:
        """Return True only for URLs on the authorized host and port."""
        try:
            parsed = urlsplit(self.canonicalize(url))
        except ScopeError:
            return False
        host = (parsed.hostname or "").lower().rstrip(".")
        return host == self.host and self._effective_port(parsed) == self.port

    def is_same_origin(self, url: str) -> bool:
        """Return True when scheme, host and port all match the target."""
        try:
            parsed = urlsplit(self.canonicalize(url))
        except ScopeError:
            return False
        return (
            parsed.scheme.lower() == self.scheme
            and self.in_scope(url)
        )

    @staticmethod
    def is_public_host(host: str) -> bool:
        """Best-effort check used only to warn about non-lab targets."""
        host = host.lower().strip("[]").rstrip(".")
        if host in {"localhost"} or host.endswith((".local", ".internal", ".test")):
            return False
        try:
            address = ipaddress.ip_address(host)
            return not (
                address.is_private
                or address.is_loopback
                or address.is_link_local
                or address.is_reserved
                or address.is_multicast
            )
        except ValueError:
            pass
        try:
            address = ipaddress.ip_address(socket.gethostbyname(host))
            return not (
                address.is_private
                or address.is_loopback
                or address.is_link_local
                or address.is_reserved
            )
        except (OSError, ValueError):
            return True
