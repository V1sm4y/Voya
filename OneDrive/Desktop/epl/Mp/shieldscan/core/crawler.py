"""Depth-limited, in-scope web crawler built on the safe requester."""

from __future__ import annotations

from collections import deque
from typing import Any
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from shieldscan.core.models import CrawlResult, EndpointRecord, FormRecord
from shieldscan.core.requester import ResponseData, SafeRequester
from shieldscan.core.scope import Scope

SKIP_SCHEMES = ("javascript:", "mailto:", "tel:", "data:", "ftp:", "file:", "#")
LINK_TAGS = (("a", "href"), ("area", "href"), ("iframe", "src"), ("frame", "src"))


class Crawler:
    """Discover in-scope URLs and HTML forms without leaving the target host."""

    def __init__(self, scope: Scope, requester: SafeRequester, max_depth: int, max_pages: int):
        self.scope = scope
        self.requester = requester
        self.max_depth = max_depth
        self.max_pages = max_pages

    def crawl(self, seed_url: str) -> CrawlResult:
        """Crawl from ``seed_url`` and return discovered endpoints and forms."""
        result = CrawlResult(seed_url=seed_url)
        queue: deque[tuple[str, int]] = deque([(self.scope.canonicalize(seed_url), 0)])
        visited: set[str] = set()
        seen_forms: set[str] = set()

        while queue and len(result.endpoints) < self.max_pages and not self.requester.exhausted:
            url, depth = queue.popleft()
            try:
                canonical = self.scope.canonicalize(url)
            except Exception:
                continue
            if canonical in visited:
                continue
            if not self.scope.in_scope(canonical):
                continue
            visited.add(canonical)

            response = self.requester.get(canonical)
            result.responses[canonical] = response
            if response.redirect_blocked_to:
                result.blocked_redirects.append(
                    {"from": canonical, "to": response.redirect_blocked_to}
                )

            endpoint = EndpointRecord(
                url=canonical,
                status_code=response.status_code,
                content_type=response.content_type,
                title=extract_title(response.text),
                depth=depth,
                source="seed" if depth == 0 else "link",
                error=response.error,
            )
            result.endpoints.append(endpoint)
            if not response.ok or not response.is_html:
                continue

            soup = BeautifulSoup(response.text, "html.parser")
            for form in extract_forms(soup, canonical):
                key = "|".join(
                    [form.action, form.method, ",".join(f["name"] for f in form.fields)]
                )
                if key not in seen_forms:
                    seen_forms.add(key)
                    result.forms.append(form)

            if depth >= self.max_depth:
                continue
            for link in extract_links(soup, canonical):
                try:
                    absolute = self.scope.canonicalize(link)
                except Exception:
                    continue
                if absolute not in visited and self.scope.in_scope(absolute):
                    queue.append((absolute, depth + 1))
        return result


def extract_title(html: str) -> str:
    """Return the HTML document title, truncated for storage."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        return (soup.title.get_text(strip=True) if soup.title else "")[:200]
    except Exception:
        return ""


def extract_links(soup: BeautifulSoup, base_url: str) -> list[str]:
    """Extract absolute in-scope candidate links from anchor and frame tags."""
    links: list[str] = []
    for tag_name, attribute in LINK_TAGS:
        for tag in soup.find_all(tag_name):
            value = tag.get(attribute)
            if not isinstance(value, str):
                continue
            value = value.strip()
            if not value or value.lower().startswith(SKIP_SCHEMES):
                continue
            if urlsplit(value).scheme and urlsplit(value).scheme.lower() not in {"http", "https"}:
                continue
            try:
                absolute = urljoin(base_url, value)
            except ValueError:
                continue
            links.append(absolute)
    return links


def extract_forms(soup: BeautifulSoup, page_url: str) -> list[FormRecord]:
    """Extract forms and their named input/select/textarea fields."""
    forms: list[FormRecord] = []
    for element in soup.find_all("form"):
        fields: list[dict[str, Any]] = []
        for tag in element.find_all(["input", "select", "textarea"]):
            name = tag.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            fields.append(
                {
                    "name": name.strip()[:120],
                    "type": (tag.get("type") or tag.name).lower()[:40],
                    "value_length": len(str(tag.get("value") or "")),
                    "required": tag.has_attr("required"),
                    "minlength": tag.get("minlength"),
                }
            )
        if not fields:
            continue
        action = str(element.get("action") or page_url).strip() or page_url
        method = str(element.get("method") or "GET").upper()
        has_password = any(f["type"] == "password" for f in fields)
        names = {f["name"].lower() for f in fields}
        is_login = has_password and bool(
            names & {"username", "user", "email", "login", "userid", "user_id"}
        )
        forms.append(
            FormRecord(
                url=page_url,
                action=action,
                method=method,
                fields=fields,
                has_password_field=has_password,
                is_login_form=is_login,
            )
        )
    return forms
