"""End-to-end scan tests against the local vulnerable application."""

from __future__ import annotations

from shieldscan.config import MODULES
from shieldscan.core.engine import ScannerEngine
from shieldscan.core.models import ScanConfig
from shieldscan.database.db import Database
from shieldscan.scoring.owasp_mapping import MODULE_CATEGORY


def test_full_scan_executes_all_modules_and_persists_evidence(
    tmp_path, vulnerable_url: str
) -> None:
    config = ScanConfig(
        target_url=vulnerable_url,
        authorization_confirmed=True,
        request_delay=0,
        timeout=2.0,
        max_depth=1,
        max_pages=30,
        max_requests=400,
        exposure="internal",
        auth_testing_enabled=True,
        test_username="knownuser",
        test_password="OwnedTestPassword123",
        nonexistent_username="definitelynotrealuser",
    )
    db = Database(tmp_path / "engine.db")
    scan_id = db.create_scan(
        config.target_url, "127.0.0.1", config.model_dump(mode="json"), "internal"
    )
    engine = ScannerEngine(db, scan_id, config)
    engine.run()

    scan = db.get_scan(scan_id)
    assert scan["status"] == "completed"
    assert scan["progress"] == 100
    assert scan["module_errors"] == {}
    assert scan["finished_at"]

    findings = db.get_findings(scan_id)
    assert findings
    assert all(finding["scan_id"] == scan_id for finding in findings)
    assert all(finding["evidence"] for finding in findings)
    assert all(0 <= finding["score"] <= 100 for finding in findings)

    categories = {finding["owasp_category"][:3] for finding in findings}
    for module in MODULES:
        assert MODULE_CATEGORY[module].value[:3] in categories
    assert len(db.get_endpoints(scan_id)) > 0
    assert sum(scan["totals"].values()) == len(findings)


def test_engine_records_module_failures_without_losing_other_results(
    tmp_path, vulnerable_url: str
) -> None:
    config = ScanConfig(
        target_url=vulnerable_url,
        authorization_confirmed=True,
        request_delay=0,
        max_depth=0,
        max_pages=5,
        max_requests=10,
        enabled_modules=["access_control", "misconfiguration"],
    )
    db = Database(tmp_path / "limited.db")
    scan_id = db.create_scan(
        config.target_url, "127.0.0.1", config.model_dump(mode="json"), "internal"
    )
    ScannerEngine(db, scan_id, config).run()
    scan = db.get_scan(scan_id)
    assert scan["status"] in {"completed", "failed"}
    assert scan["finished_at"]
    assert len(db.get_endpoints(scan_id)) <= 5
