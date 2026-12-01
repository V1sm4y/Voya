"""Transparent, configurable severity scoring engine.

Every factor is rated 0-3. The weighted sum is converted to a 0-100 score and
then to a severity band. Suspected findings can never outrank ``High`` and
informational observations are always ``Informational``; the finding status is
therefore independent and visible in all reports.
"""

from __future__ import annotations

from typing import Any

from shieldscan.core.models import Confidence, Exposure, Finding, FindingStatus, Severity

FACTOR_NAMES = ("impact", "exploitability", "confidence", "evidence_quality", "exposure")

DEFAULT_WEIGHTS: dict[str, float] = {
    "impact": 0.35,
    "exploitability": 0.25,
    "confidence": 0.20,
    "evidence_quality": 0.12,
    "exposure": 0.08,
}

DEFAULT_THRESHOLDS: dict[str, int] = {
    "Critical": 85,
    "High": 65,
    "Medium": 45,
    "Low": 20,
}

EXPOSURE_RATINGS: dict[Exposure, int] = {
    Exposure.LAB: 1,
    Exposure.INTERNAL: 2,
    Exposure.EXTERNAL: 3,
}

CONFIDENCE_RATINGS: dict[Confidence, int] = {
    Confidence.LOW: 1,
    Confidence.MEDIUM: 2,
    Confidence.HIGH: 3,
}

SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFORMATIONAL: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def score_finding(
    finding: Finding,
    exposure: Exposure = Exposure.INTERNAL,
    *,
    weights: dict[str, float] | None = None,
    thresholds: dict[str, int] | None = None,
) -> Finding:
    """Populate score, severity and a human-readable scoring explanation."""
    active_weights = weights or DEFAULT_WEIGHTS
    active_thresholds = thresholds or DEFAULT_THRESHOLDS
    supplied = finding.scoring_factors or {}
    factors: dict[str, int] = {}
    factors["impact"] = clamp_factor(supplied.get("impact", 2))
    factors["exploitability"] = clamp_factor(supplied.get("exploitability", 2))
    factors["confidence"] = clamp_factor(
        supplied.get("confidence", CONFIDENCE_RATINGS.get(finding.confidence, 1))
    )
    factors["evidence_quality"] = clamp_factor(
        supplied.get("evidence_quality", 2 if finding.evidence else 1)
    )
    factors["exposure"] = clamp_factor(
        supplied.get("exposure", EXPOSURE_RATINGS.get(exposure, 2))
    )

    raw = sum(active_weights[name] * factors[name] for name in FACTOR_NAMES)
    score = round((raw / 3.0) * 100.0, 1)

    severity = Severity.INFORMATIONAL
    for name, minimum in (
        ("Critical", active_thresholds["Critical"]),
        ("High", active_thresholds["High"]),
        ("Medium", active_thresholds["Medium"]),
        ("Low", active_thresholds["Low"]),
    ):
        if score >= minimum:
            severity = Severity(name)
            break

    if finding.status is FindingStatus.INFORMATIONAL:
        severity = Severity.INFORMATIONAL
    elif finding.status is FindingStatus.POTENTIAL and SEVERITY_RANK[severity] > SEVERITY_RANK[Severity.HIGH]:
        severity = Severity.HIGH

    finding.score = score
    finding.severity = severity
    parts = [f"{name}={factors[name]}/3 (weight {active_weights[name]:.2f})" for name in FACTOR_NAMES]
    finding.score_explanation = (
        f"Weighted score {score:.1f}/100 from {', '.join(parts)}. "
        f"Status '{finding.status.value}' and exposure '{exposure.value}' applied; "
        f"resulting severity: {severity.value}."
    )
    return finding


def clamp_factor(value: Any) -> int:
    """Coerce a scoring factor into the 0-3 range."""
    try:
        return max(0, min(3, int(value)))
    except (TypeError, ValueError):
        return 1


def severity_counts(findings: list[Finding]) -> dict[str, int]:
    """Count findings by severity, including zero-valued buckets."""
    counts = {severity.value: 0 for severity in Severity}
    for finding in findings:
        counts[finding.severity.value] += 1
    return counts
