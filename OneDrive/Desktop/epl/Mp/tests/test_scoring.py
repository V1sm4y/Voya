"""Severity scoring engine tests."""

from __future__ import annotations

from shieldscan.core.models import (
    Confidence,
    Exposure,
    Finding,
    FindingStatus,
    OWASPCategory,
)
from shieldscan.scoring.severity import score_finding, severity_counts


def make_finding(**overrides: object) -> Finding:
    """Create a minimal finding for scoring tests."""
    values: dict[str, object] = {
        "id": "finding-test",
        "scan_id": "scan-test",
        "target_url": "http://127.0.0.1/",
        "endpoint": "http://127.0.0.1/",
        "title": "Test",
        "description": "Test finding",
        "owasp_category": OWASPCategory.A03,
        "confidence": Confidence.HIGH,
        "status": FindingStatus.VERIFIED,
        "scoring_factors": {
            "impact": 3,
            "exploitability": 3,
            "confidence": 3,
            "evidence_quality": 3,
            "exposure": 3,
        },
    }
    values.update(overrides)
    return Finding(**values)  # type: ignore[arg-type]


def test_high_impact_verified_finding_is_critical() -> None:
    finding = score_finding(make_finding(), Exposure.EXTERNAL)
    assert finding.severity.value == "Critical"
    assert finding.score == 100.0
    assert "Weighted score" in finding.score_explanation


def test_potential_findings_cannot_out_rank_high() -> None:
    finding = score_finding(make_finding(status=FindingStatus.POTENTIAL), Exposure.EXTERNAL)
    assert finding.severity.value == "High"
    assert finding.score == 100.0


def test_informational_status_forces_informational_severity() -> None:
    finding = score_finding(make_finding(status=FindingStatus.INFORMATIONAL), Exposure.EXTERNAL)
    assert finding.severity.value == "Informational"


def test_lab_exposure_lowers_severity() -> None:
    finding = make_finding()
    finding.scoring_factors.pop("exposure")
    external = score_finding(make_finding(), Exposure.EXTERNAL)
    scored = score_finding(finding, Exposure.LAB)
    assert scored.score < external.score
    assert "exposure 'lab'" in scored.score_explanation


def test_low_factors_produce_low_severity() -> None:
    finding = make_finding(
        scoring_factors={
            "impact": 0,
            "exploitability": 0,
            "confidence": 1,
            "evidence_quality": 1,
            "exposure": 1,
        }
    )
    scored = score_finding(finding, Exposure.LAB)
    assert scored.severity.value in {"Low", "Informational"}


def test_severity_counts_include_all_buckets() -> None:
    findings = [score_finding(make_finding(), Exposure.EXTERNAL)]
    counts = severity_counts(findings)
    assert counts["Critical"] == 1
    assert set(counts) == {"Critical", "High", "Medium", "Low", "Informational"}
