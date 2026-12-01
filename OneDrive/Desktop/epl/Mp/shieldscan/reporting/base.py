"""Shared report assembly from persisted scan data."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shieldscan.config import MODULE_LABELS
from shieldscan.core.models import Severity
from shieldscan.scoring.owasp_mapping import CATEGORY_LABELS

SEVERITY_BANDS = tuple(severity.value for severity in Severity)

METHODOLOGY = [
    "Scope was restricted to the authorized host and effective port; redirects leaving scope were blocked.",
    "A depth-limited crawler discovered pages and HTML forms using GET requests only.",
    "Five OWASP-aligned modules analyzed responses: A01, A02, A03, A05 and A07.",
    "SQL and XSS checks used inert, non-destructive probes with baseline comparison and context-aware reflection analysis.",
    "Authentication checks were disabled unless explicitly configured with owned test credentials and strict attempt limits.",
    "Every finding was scored with a documented weighted model and assigned a verified/potential/informational status.",
]

LIMITATIONS = [
    "Automated scanning cannot prove the absence of vulnerabilities; manual validation is required.",
    "A 200 response is never treated as proof of an access-control flaw without configured account comparisons.",
    "JavaScript-heavy single-page applications may be under-crawled; no browser or JavaScript execution is performed.",
    "Blind/time-based injection, stored XSS and second-order vulnerabilities are outside scope.",
    "Business-logic flaws, privilege escalation chains and chained attacks require manual testing.",
    "Account lockout and brute-force resistance are not assessed beyond the configured attempt limit.",
    "TLS findings reflect the certificate presented at scan time and Python's default trust store.",
]


def build_report_context(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize database records into a report-ready context."""
    scan = data["scan"]
    findings = data["findings"]
    severity_counts = Counter(item["severity"] for item in findings)
    category_counts = Counter(item["owasp_category"] for item in findings)
    status_counts = Counter(item["status"] for item in findings)
    module_counts = Counter(item.get("module", "") for item in findings)
    config = scan.get("config", {})
    enabled = config.get("enabled_modules", [])
    total = len(findings)
    high_plus = severity_counts["Critical"] + severity_counts["High"]
    return {
        "scan": scan,
        "config": config,
        "findings": findings,
        "endpoints": data.get("endpoints", []),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "high_plus": high_plus,
        "severity_counts": {
            band: severity_counts.get(band, 0) for band in SEVERITY_BANDS
        },
        "severity_bars": {
            band: round(100 * severity_counts.get(band, 0) / total, 1) if total else 0.0
            for band in SEVERITY_BANDS
        },
        "category_counts": [
            {
                "code": category.value[:3],
                "label": label,
                "count": sum(
                    count
                    for key, count in category_counts.items()
                    if key.startswith(category.value[:3])
                ),
            }
            for category, label in CATEGORY_LABELS.items()
        ],
        "status_counts": {
            key: status_counts.get(key, 0)
            for key in ("verified", "potential", "informational")
        },
        "modules": [
            {
                "name": MODULE_LABELS.get(module, module),
                "enabled": True,
                "findings": module_counts.get(module, 0),
                "error": scan.get("module_errors", {}).get(module),
            }
            for module in enabled
        ],
        "methodology": METHODOLOGY,
        "limitations": LIMITATIONS,
    }


def ensure_report_dir(directory: str | Path) -> Path:
    """Create the report output directory when needed."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path
