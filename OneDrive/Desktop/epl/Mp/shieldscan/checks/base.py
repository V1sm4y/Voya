"""Shared context and helpers for vulnerability checks."""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from shieldscan.core.crawler import CrawlResult
from shieldscan.core.models import (
    Confidence,
    EvidenceItem,
    Finding,
    FindingStatus,
    ScanConfig,
)
from shieldscan.core.requester import ResponseData, SafeRequester
from shieldscan.core.scope import Scope
from shieldscan.scoring.owasp_mapping import MODULE_CATEGORY, cwe_for


@dataclass
class ScanContext:
    """Everything a check needs; checks never access the database directly."""

    config: ScanConfig
    scope: Scope
    requester: SafeRequester
    crawl: CrawlResult
    scan_id: str
    progress: Callable[[str], None] = field(default=lambda message: None)

    @property
    def target_url(self) -> str:
        return self.config.target_url


def finding_id(scan_id: str, key: str, endpoint: str, title: str) -> str:
    """Create a stable unique identifier for a finding."""
    digest = hashlib.sha1(
        f"{scan_id}|{key}|{endpoint}|{title}".encode("utf-8", "replace")
    ).hexdigest()[:12]
    return f"{key}-{digest}"


def build_finding(
    ctx: ScanContext,
    *,
    module: str,
    key: str,
    endpoint: str,
    title: str,
    description: str,
    detection_method: str,
    remediation: str,
    confidence: Confidence = Confidence.MEDIUM,
    status: FindingStatus = FindingStatus.POTENTIAL,
    evidence: list[EvidenceItem] | None = None,
    http_status: int | None = None,
    factors: dict[str, int] | None = None,
) -> Finding:
    """Construct a fully structured finding with consistent OWASP/CWE mapping."""
    return Finding(
        id=finding_id(ctx.scan_id, key, endpoint, title),
        scan_id=ctx.scan_id,
        target_url=ctx.target_url,
        endpoint=endpoint,
        title=title,
        description=description,
        owasp_category=MODULE_CATEGORY[module],
        confidence=confidence,
        status=status,
        evidence=evidence or [],
        detection_method=detection_method,
        http_status=http_status,
        remediation=remediation,
        cwe=cwe_for(key),
        scoring_factors=factors or {},
        module=module,
    )


def mask_sensitive_headers(headers: dict[str, Any]) -> dict[str, Any]:
    """Mask credential-bearing headers before storing evidence."""
    masked: dict[str, Any] = {}
    for key, value in headers.items():
        if key.lower() in {"cookie", "set-cookie", "authorization", "proxy-authorization"}:
            masked[key] = "********"
        else:
            masked[key] = value
    return masked


def response_evidence(
    response: ResponseData,
    *,
    kind: str = "http_response",
    rationale: str = "",
    data: dict[str, Any] | None = None,
) -> EvidenceItem:
    """Convert a response into an evidence item with credentials masked."""
    payload = response.evidence()
    payload["headers"] = mask_sensitive_headers(payload["headers"])
    body = re.sub(
        r"(?i)((?:password|passwd|token|secret)=)[^&]*",
        r"\1********",
        response.request_body,
    )
    return EvidenceItem(
        kind=kind,
        request={
            "method": response.method,
            "url": response.url,
            "headers": mask_sensitive_headers(response.request_headers),
            "body": body,
        },
        response=payload,
        rationale=rationale,
        data=data or {},
    )


def context_snippet(text: str, needle: str, radius: int = 140) -> str:
    """Return a bounded excerpt around ``needle`` for evidence."""
    index = text.find(needle)
    if index < 0:
        return text[: radius * 2]
    start = max(0, index - radius)
    end = min(len(text), index + len(needle) + radius)
    return text[start:end]


def body_similarity(first: str, second: str, limit: int = 8000) -> float:
    """Return a 0-1 similarity score for two response bodies."""
    first_norm = re.sub(r"\s+", " ", first[:limit]).strip()
    second_norm = re.sub(r"\s+", " ", second[:limit]).strip()
    if first_norm == second_norm:
        return 1.0
    if not first_norm or not second_norm:
        return 0.0
    return difflib.SequenceMatcher(None, first_norm, second_norm, autojunk=False).ratio()


def unique_urls(ctx: ScanContext) -> list[str]:
    """Return discovered endpoints that produced a usable HTTP response."""
    return [
        point.url
        for point in ctx.crawl.endpoints
        if ctx.crawl.responses.get(point.url) and ctx.crawl.responses[point.url].ok
    ]


def redact(value: str, visible: int = 4) -> str:
    """Redact a secret-like value while leaving enough for identification."""
    if len(value) <= visible:
        return "*" * len(value)
    return f"{value[:visible]}{'*' * min(12, len(value) - visible)}"
