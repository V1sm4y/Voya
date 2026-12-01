"""CSV finding export from persisted scan records."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from shieldscan.reporting.base import ensure_report_dir

FIELDS = (
    "finding_id",
    "scan_id",
    "target_url",
    "endpoint",
    "title",
    "owasp_category",
    "severity",
    "confidence",
    "status",
    "cwe",
    "http_status",
    "score",
    "detection_method",
    "description",
    "remediation",
    "timestamp",
    "evidence_summary",
)


def finding_row(finding: dict) -> dict:
    """Flatten a finding record for CSV export."""
    evidence_summary = " | ".join(
        f"{item.get('kind', 'evidence')}: {item.get('rationale', '')}"
        for item in finding.get("evidence", [])
    )
    return {
        "finding_id": finding.get("id", ""),
        "scan_id": finding.get("scan_id", ""),
        "target_url": finding.get("target_url", ""),
        "endpoint": finding.get("endpoint", ""),
        "title": finding.get("title", ""),
        "owasp_category": finding.get("owasp_category", ""),
        "severity": finding.get("severity", ""),
        "confidence": finding.get("confidence", ""),
        "status": finding.get("status", ""),
        "cwe": json.dumps(finding.get("cwe", [])),
        "http_status": finding.get("http_status", ""),
        "score": finding.get("score", 0),
        "detection_method": finding.get("detection_method", ""),
        "description": finding.get("description", ""),
        "remediation": finding.get("remediation", ""),
        "timestamp": finding.get("timestamp", ""),
        "evidence_summary": evidence_summary[:1200],
    }


def generate_csv_report(data: dict, output_dir: str | Path) -> str:
    """Write a CSV report and return its absolute path."""
    directory = ensure_report_dir(output_dir)
    output = directory / f"shieldscan-{data['scan']['id']}.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for finding in data["findings"]:
            writer.writerow(finding_row(finding))
    return str(output.resolve())
