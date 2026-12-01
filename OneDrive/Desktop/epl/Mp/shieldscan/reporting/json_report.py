"""JSON report export from persisted scan records."""

from __future__ import annotations

import json
from pathlib import Path

from shieldscan.reporting.base import (
    LIMITATIONS,
    METHODOLOGY,
    build_report_context,
    ensure_report_dir,
)


def build_json_payload(data: dict) -> dict:
    """Build the complete JSON-serializable report payload."""
    context = build_report_context(data)
    return {
        "schema_version": "1.0",
        "tool": "ShieldScan",
        "scan": context["scan"],
        "generated_at": context["generated_at"],
        "summary": {
            "total_findings": context["total"],
            "critical_high_findings": context["high_plus"],
            "severity_distribution": context["severity_counts"],
            "owasp_distribution": context["category_counts"],
            "status_distribution": context["status_counts"],
        },
        "modules": context["modules"],
        "endpoints": context["endpoints"],
        "findings": context["findings"],
        "methodology": METHODOLOGY,
        "limitations": LIMITATIONS,
    }


def generate_json_report(data: dict, output_dir: str | Path) -> str:
    """Write a JSON report and return its absolute path."""
    directory = ensure_report_dir(output_dir)
    output = directory / f"shieldscan-{data['scan']['id']}.json"
    output.write_text(
        json.dumps(build_json_payload(data), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return str(output.resolve())
