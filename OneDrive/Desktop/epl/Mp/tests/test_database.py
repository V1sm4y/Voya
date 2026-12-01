"""SQLite persistence tests."""

from __future__ import annotations

from shieldscan.core.models import ScanConfig
from shieldscan.database.db import Database


def test_multiple_scans_do_not_overwrite(tmp_path) -> None:
    db = Database(tmp_path / "test.db")
    config = ScanConfig(target_url="http://127.0.0.1:9/", authorization_confirmed=True)
    encoded = config.model_dump(mode="json")
    first = db.create_scan(config.target_url, "127.0.0.1", encoded, "internal")
    second = db.create_scan(config.target_url, "127.0.0.1", encoded, "internal")
    assert first != second
    db.update_scan(first, status="completed", progress=100)
    assert db.get_scan(first)["status"] == "completed"
    assert db.get_scan(second)["status"] == "queued"
    assert len(db.list_scans()) == 2
    assert db.get_stats()["total_scans"] == 2


def test_findings_evidence_and_filters(tmp_path, vulnerable_url: str, context_factory) -> None:
    from shieldscan.checks import injection
    from shieldscan.scoring.severity import score_finding

    ctx = context_factory(vulnerable_url)
    finding = next(iter(injection.check_sql_injection(ctx, injection.injection_targets(ctx))), None)
    assert finding is not None
    score_finding(finding)
    db = Database(tmp_path / "findings.db")
    config = ScanConfig(target_url=vulnerable_url, authorization_confirmed=True)
    scan_id = db.create_scan(
        vulnerable_url, "127.0.0.1", config.model_dump(mode="json"), "internal"
    )
    db.add_finding(scan_id, finding)
    db.add_endpoint(scan_id, {"url": vulnerable_url, "status_code": 200, "depth": 0})

    assert db.get_finding(finding.id)["title"] == finding.title
    assert db.get_evidence(finding.id)
    assert len(db.get_findings(scan_id)) == 1
    assert db.get_findings(scan_id, severity=finding.severity.value)
    assert db.get_findings(scan_id, category="A03")
    assert db.get_findings(scan_id, search="SQL injection")
    assert db.get_findings(scan_id, search="does-not-exist") == []
    assert len(db.get_endpoints(scan_id)) == 1
    assert db.scan_report_data(scan_id)["findings"][0]["id"] == finding.id
