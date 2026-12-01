"""Structured, serializable data models used across ShieldScan."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from shieldscan.config import (
    DEFAULT_AUTH_ATTEMPT_LIMIT,
    DEFAULT_DELAY,
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_PAGES,
    DEFAULT_MAX_REDIRECTS,
    DEFAULT_MAX_REQUESTS,
    DEFAULT_SENSITIVE_FILES,
    DEFAULT_TIMEOUT,
    DEFAULT_FORCED_PATHS,
    DEFAULT_USER_AGENT,
    MODULES,
)


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Severity(str, Enum):
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    INFORMATIONAL = "Informational"


SEVERITY_ORDER: tuple[Severity, ...] = (
    Severity.INFORMATIONAL,
    Severity.LOW,
    Severity.MEDIUM,
    Severity.HIGH,
    Severity.CRITICAL,
)


class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class FindingStatus(str, Enum):
    """Evidence strength classification shown verbatim in reports."""

    VERIFIED = "verified"
    POTENTIAL = "potential"
    INFORMATIONAL = "informational"


class OWASPCategory(str, Enum):
    A01 = "A01:2021 - Broken Access Control"
    A02 = "A02:2021 - Cryptographic Failures"
    A03 = "A03:2021 - Injection"
    A05 = "A05:2021 - Security Misconfiguration"
    A07 = "A07:2021 - Identification and Authentication Failures"


class Exposure(str, Enum):
    LAB = "lab"
    INTERNAL = "internal"
    EXTERNAL = "external"


class ScanConfig(BaseModel):
    """Validated configuration for a single scan."""

    target_url: str
    authorization_confirmed: bool = False
    max_depth: int = DEFAULT_MAX_DEPTH
    request_delay: float = DEFAULT_DELAY
    timeout: float = DEFAULT_TIMEOUT
    max_requests: int = DEFAULT_MAX_REQUESTS
    max_pages: int = DEFAULT_MAX_PAGES
    max_redirects: int = DEFAULT_MAX_REDIRECTS
    user_agent: str = DEFAULT_USER_AGENT
    enabled_modules: list[str] = Field(default_factory=lambda: list(MODULES))
    exposure: Exposure = Exposure.INTERNAL
    follow_internal_redirects: bool = True
    forced_paths: list[str] = Field(default_factory=lambda: list(DEFAULT_FORCED_PATHS))
    sensitive_files: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SENSITIVE_FILES)
    )

    auth_testing_enabled: bool = False
    auth_attempt_limit: int = DEFAULT_AUTH_ATTEMPT_LIMIT
    test_username: str = ""
    test_password: str = ""
    nonexistent_username: str = ""
    authorization_checks: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("target_url")
    @classmethod
    def _strip_target(cls, value: str) -> str:
        return value.strip()

    @field_validator("request_delay", "timeout")
    @classmethod
    def _positive_float(cls, value: float) -> float:
        if value < 0 or value > 120:
            raise ValueError("must be between 0 and 120 seconds")
        return value

    @field_validator("max_depth", "max_pages", "max_requests", "max_redirects")
    @classmethod
    def _bounded_int(cls, value: int, info: Any) -> int:
        limits = {
            "max_depth": (0, 8),
            "max_pages": (1, 500),
            "max_requests": (1, 2000),
            "max_redirects": (0, 10),
        }
        low, high = limits.get(info.field_name or "", (0, 100))
        if not low <= value <= high:
            raise ValueError(f"must be between {low} and {high}")
        return value

    @model_validator(mode="after")
    def _validate_model(self) -> "ScanConfig":
        if not self.authorization_confirmed:
            raise ValueError("authorization_confirmed must be true")
        if not self.target_url:
            raise ValueError("target_url is required")
        unknown = set(self.enabled_modules) - set(MODULES)
        if unknown:
            raise ValueError(f"unknown modules: {sorted(unknown)}")
        if not self.enabled_modules:
            raise ValueError("at least one module must be enabled")
        if self.auth_testing_enabled and not (self.test_username and self.test_password):
            raise ValueError(
                "auth_testing_enabled requires test_username and test_password "
                "for an account owned by the testing team"
            )
        if self.auth_attempt_limit > 3:
            raise ValueError("auth_attempt_limit must not exceed 3")
        return self


class EvidenceItem(BaseModel):
    """A single piece of request/response evidence for a finding."""

    kind: str
    request: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class Finding(BaseModel):
    """Complete finding record, shared by scanner, database and reports."""

    id: str
    scan_id: str
    target_url: str
    endpoint: str
    title: str
    description: str
    owasp_category: OWASPCategory
    severity: Severity = Severity.INFORMATIONAL
    confidence: Confidence = Confidence.LOW
    status: FindingStatus = FindingStatus.POTENTIAL
    evidence: list[EvidenceItem] = Field(default_factory=list)
    detection_method: str = ""
    http_status: int | None = None
    remediation: str = ""
    timestamp: datetime = Field(default_factory=utcnow)
    cwe: list[str] = Field(default_factory=list)
    score: float = 0.0
    score_explanation: str = ""
    scoring_factors: dict[str, int] = Field(default_factory=dict)
    module: str = ""


class FormRecord(BaseModel):
    url: str
    action: str
    method: str
    fields: list[dict[str, Any]] = Field(default_factory=list)
    has_password_field: bool = False
    is_login_form: bool = False


class EndpointRecord(BaseModel):
    url: str
    method: str = "GET"
    status_code: int | None = None
    content_type: str = ""
    title: str = ""
    depth: int = 0
    source: str = "seed"
    error: str = ""


class CrawlResult(BaseModel):
    seed_url: str
    endpoints: list[EndpointRecord] = Field(default_factory=list)
    forms: list[FormRecord] = Field(default_factory=list)
    blocked_redirects: list[dict[str, Any]] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    responses: dict[str, Any] = Field(default_factory=dict)


class ScanRecord(BaseModel):
    id: str
    target_url: str
    host: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    config: ScanConfig
    progress: int = 0
    message: str = ""
    totals: dict[str, int] = Field(default_factory=dict)
    module_errors: dict[str, str] = Field(default_factory=dict)
