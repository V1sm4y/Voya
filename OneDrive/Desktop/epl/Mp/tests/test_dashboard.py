"""Dashboard route tests using real database-backed data."""

from __future__ import annotations

from shieldscan.app import create_app


def test_dashboard_pages_and_scan_submission(tmp_path) -> None:
    app = create_app(
        {
            "TESTING": True,
            "SHIELDSCAN_DB": str(tmp_path / "dashboard.db"),
            "SHIELDSCAN_REPORT_DIR": str(tmp_path / "reports"),
        }
    )
    client = app.test_client()

    for path in ("/", "/scans/new", "/findings", "/health"):
        assert client.get(path).status_code == 200

    rejected = client.post(
        "/scans",
        data={"target_url": "http://127.0.0.1:9/", "modules": ["misconfiguration"]},
        follow_redirects=True,
    )
    assert b"explicitly authorized" in rejected.data.lower()

    created = client.post(
        "/scans",
        data={
            "target_url": "http://127.0.0.1:9/",
            "authorization_confirmed": "on",
            "modules": ["misconfiguration"],
            "max_depth": "0",
            "request_delay": "0",
        },
        follow_redirects=True,
    )
    assert created.status_code == 200
    scan = app.extensions["shieldscan_db"].list_scans()[0]
    assert scan["config"]["enabled_modules"] == ["misconfiguration"]

    assert client.get(f"/scans/{scan['id']}").status_code == 200
    assert client.get(f"/api/scans/{scan['id']}").get_json()["id"] == scan["id"]
    assert client.get(f"/reports/{scan['id']}").status_code == 200
    for fmt in ("html", "json", "csv"):
        response = client.get(f"/reports/{scan['id']}/{fmt}")
        assert response.status_code == 200
        assert len(response.data) > 20

    assert client.get("/scans/does-not-exist").status_code == 404
    assert client.get("/reports/does-not-exist").status_code == 404
