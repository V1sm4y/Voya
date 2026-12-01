"""Report generation tests against persisted database records."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from shieldscan.core.models import ScanConfig
from shieldscan.database.db import Database
from shieldscan.reporting.csv_report import generate_csv_report
from shieldscan.reporting.html_report import generate_html_report
from shieldscan.reporting.json_report import generate_json_report


def build_report_data(tmp_path: Path, vulnerable_url: str, context_factory) -> tuple[Database, str]:
    """Create a database with one real finding for report tests."""
    from shieldscan.checks import injection
    from shieldscan.scoring.severity import score_finding

    ctx = context_factory(vulnerable_url)
    finding = next(iter(injection.check_sql_injection(ctx, injection.injection_targets(ctx))), None)
    assert finding is not None
    score_finding(finding)
    db = Database(tmp_path / "reports.db")
    config = ScanConfig(target_url=vulnerable_url, authorization_confirmed=True)
    scan_id = db.create_scan(
        vulnerable_url, "127.0.0.1", config.model_dump(mode="json"), "internal"
    )
    db.add_finding(scan_id, finding)
    db.add_endpoint(scan_id, {"url": vulnerable_url, "status_code": 200, "depth": 0})
    return db, scan_id


def test_html_report_contains_sections(tmp_path, vulnerable_url, context_factory) -> None:
    db, scan_id = build_report_data(tmp_path, vulnerable_url, context_factory)
    path = Path(generate_html_report(db.scan_report_data(scan_id), tmp_path / "reports"))
    content = path.read_text(encoding="utf-8")
    assert "Executive summary" in content
    assert "Methodology" in content
    assert "Limitations" in content
    assert "potential" in content


def test_json_report_is_valid_and_complete(tmp_path, vulnerable_url, context_factory) -> None:
    db, scan_id = build_report_data(tmp_path, vulnerable_url, context_factory)
    path = Path(generate_json_report(db.scan_report_data(scan_id), tmp_path / "reports"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["scan"]["id"] == scan_id
    assert payload["summary"]["total_findings"] == 1
    assert payload["findings"][0]["evidence"]


def test_csv_report_has_one_row_per_finding(tmp_path, vulnerable_url, context_factory) -> None:
    db, scan_id = build_report_data(tmp_path, vulnerable_url, context_factory)
    path = Path(generate_csv_report(db.scan_report_data(scan_id), tmp_path / "reports"))
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["owasp_category"].startswith("A03")
    assert rows[0]["status"] == "potential"
