"""Dashboard routes backed exclusively by persisted scan data."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from pydantic import ValidationError

from shieldscan.config import (
    DEFAULT_FORCED_PATHS,
    DEFAULT_SENSITIVE_FILES,
    MODULES,
    MODULE_LABELS,
)
from shieldscan.core.engine import ScannerEngine
from shieldscan.core.models import Exposure, ScanConfig
from shieldscan.core.scope import Scope, ScopeError
from shieldscan.database.db import Database
from shieldscan.reporting.csv_report import generate_csv_report
from shieldscan.reporting.html_report import generate_html_report
from shieldscan.reporting.json_report import generate_json_report
from shieldscan.scoring.owasp_mapping import CATEGORY_LABELS
from shieldscan.core.models import Severity

dashboard = Blueprint("dashboard", __name__)


def parse_path_list(raw: str, defaults: tuple[str, ...]) -> list[str]:
    """Parse a newline-separated path override, falling back to defaults."""
    values = [line.strip() for line in raw.splitlines() if line.strip()]
    return values or list(defaults)


def get_db() -> Database:
    """Return the application's database instance."""
    return current_app.extensions["shieldscan_db"]


def report_dir() -> str:
    """Return the configured report output directory."""
    return str(current_app.config["SHIELDSCAN_REPORT_DIR"])


@dashboard.app_context_processor
def inject_globals() -> dict[str, Any]:
    """Expose shared reference data to templates."""
    return {
        "module_labels": MODULE_LABELS,
        "category_labels": CATEGORY_LABELS,
        "severities": [severity.value for severity in Severity],
    }


@dashboard.route("/")
def overview():
    """Show real aggregate statistics and recent scans."""
    db = get_db()
    return render_template(
        "overview.html",
        stats=db.get_stats(),
        scans=db.list_scans(limit=10),
    )


@dashboard.route("/scans/new")
def new_scan():
    """Render the authorized scan configuration form."""
    return render_template("new_scan.html", modules=MODULES, exposures=[item.value for item in Exposure])


@dashboard.route("/scans", methods=["POST"])
def create_scan():
    """Validate input, create a persistent scan record and start a worker thread."""
    db = get_db()
    form = request.form
    if form.get("authorization_confirmed") != "on":
        flash("You must confirm explicit authorization before starting a scan.", "error")
        return redirect(url_for("dashboard.new_scan"))

    try:
        scope = Scope(form.get("target_url", ""), allow_private=True)
    except ScopeError as exc:
        flash(f"Invalid target: {exc}", "error")
        return redirect(url_for("dashboard.new_scan"))

    authorization_checks: list[dict[str, Any]] = []
    raw_checks = form.get("authorization_checks", "").strip()
    if raw_checks:
        try:
            parsed = json.loads(raw_checks)
            if not isinstance(parsed, list):
                raise ValueError("must be a JSON list")
            authorization_checks = parsed
        except (ValueError, json.JSONDecodeError) as exc:
            flash(f"Authorization checks JSON is invalid: {exc}", "error")
            return redirect(url_for("dashboard.new_scan"))

    try:
        config = ScanConfig(
            target_url=scope.target_url,
            authorization_confirmed=True,
            max_depth=int(form.get("max_depth", 2)),
            request_delay=float(form.get("request_delay", 0.2)),
            timeout=float(form.get("timeout", 5.0)),
            max_pages=int(form.get("max_pages", 60)),
            max_requests=int(form.get("max_requests", 400)),
            exposure=Exposure(form.get("exposure", "internal")),
            enabled_modules=form.getlist("modules") or list(MODULES),
            follow_internal_redirects=form.get("follow_redirects") == "on",
            auth_testing_enabled=form.get("auth_testing_enabled") == "on",
            auth_attempt_limit=int(form.get("auth_attempt_limit", 2)),
            test_username=form.get("test_username", "").strip(),
            test_password=form.get("test_password", ""),
            nonexistent_username=form.get("nonexistent_username", "").strip(),
            authorization_checks=authorization_checks,
            forced_paths=parse_path_list(form.get("forced_paths", ""), DEFAULT_FORCED_PATHS),
            sensitive_files=parse_path_list(
                form.get("sensitive_files", ""), DEFAULT_SENSITIVE_FILES
            ),
        )
    except (ValidationError, ValueError) as exc:
        flash(f"Invalid scan configuration: {exc}", "error")
        return redirect(url_for("dashboard.new_scan"))

    scan_id = db.create_scan(
        config.target_url, scope.host, config.model_dump(mode="json"), config.exposure.value
    )
    Path(report_dir()).mkdir(parents=True, exist_ok=True)
    app = current_app._get_current_object()
    if os.environ.get("VERCEL"):
        # Vercel serverless: run inline; scan must finish within function timeout.
        run_scan_worker(app, scan_id, config)
        flash(f"Scan {scan_id} completed.", "success")
    else:
        worker = threading.Thread(
            target=run_scan_worker,
            args=(app, scan_id, config),
            name=f"shieldscan-{scan_id}",
            daemon=True,
        )
        worker.start()
        flash(f"Scan {scan_id} started.", "success")
    return redirect(url_for("dashboard.scan_detail", scan_id=scan_id))


def run_scan_worker(app, scan_id: str, config: ScanConfig) -> None:
    """Run a scan in a background thread using the application's database."""
    engine = ScannerEngine(app.extensions["shieldscan_db"], scan_id, config)
    engine.run()


@dashboard.route("/scans/<scan_id>")
def scan_detail(scan_id: str):
    """Show scan progress, discovered endpoints, module state and findings."""
    db = get_db()
    scan = db.get_scan(scan_id)
    if not scan:
        return render_template("not_found.html", message="Scan not found"), 404
    return render_template(
        "scan_detail.html",
        scan=scan,
        endpoints=db.get_endpoints(scan_id),
        findings=db.get_findings(scan_id),
    )


@dashboard.route("/api/scans/<scan_id>")
def scan_progress(scan_id: str):
    """Return live progress derived from the scan record (for dashboard polling)."""
    db = get_db()
    scan = db.get_scan(scan_id)
    if not scan:
        return jsonify({"error": "not_found"}), 404
    return jsonify(
        {
            "id": scan["id"],
            "status": scan["status"],
            "progress": scan["progress"],
            "message": scan["message"],
            "totals": scan["totals"],
            "finished_at": scan["finished_at"],
            "findings_count": len(db.get_findings(scan_id)),
            "endpoints_count": len(db.get_endpoints(scan_id)),
            "module_errors": scan["module_errors"],
        }
    )


@dashboard.route("/findings")
def findings():
    """List findings with real database-backed filters."""
    db = get_db()
    filters = {
        "severity": request.args.get("severity", "").strip(),
        "category": request.args.get("category", "").strip(),
        "endpoint": request.args.get("endpoint", "").strip(),
        "status": request.args.get("status", "").strip(),
        "search": request.args.get("q", "").strip(),
    }
    clean_filters = {key: value for key, value in filters.items() if value}
    all_findings = db.get_findings(limit=5000)
    endpoints = sorted({item["endpoint"] for item in all_findings})
    return render_template(
        "findings.html",
        findings=db.get_findings(**clean_filters),
        filters=filters,
        endpoints=endpoints,
    )


@dashboard.route("/findings/<finding_id>")
def finding_detail(finding_id: str):
    """Show one finding with its evidence and remediation."""
    db = get_db()
    finding = db.get_finding(finding_id)
    if not finding:
        return render_template("not_found.html", message="Finding not found"), 404
    return render_template(
        "finding_detail.html",
        finding=finding,
        evidence=db.get_evidence(finding_id),
        scan=db.get_scan(finding["scan_id"]),
    )


@dashboard.route("/reports/<scan_id>")
def reports(scan_id: str):
    """Show report generation options for a persisted scan."""
    db = get_db()
    data = db.scan_report_data(scan_id)
    if not data:
        return render_template("not_found.html", message="Scan not found"), 404
    return render_template("reports.html", data=data)


@dashboard.route("/reports/<scan_id>/<format_key>")
def download_report(scan_id: str, format_key: str):
    """Generate and download an HTML, JSON or CSV report from database records."""
    db = get_db()
    data = db.scan_report_data(scan_id)
    if not data:
        return render_template("not_found.html", message="Scan not found"), 404
    generators = {
        "html": (generate_html_report, "text/html"),
        "json": (generate_json_report, "application/json"),
        "csv": (generate_csv_report, "text/csv"),
    }
    if format_key not in generators:
        return render_template("not_found.html", message="Unknown report format"), 404
    generator, mimetype = generators[format_key]
    output = generator(data, report_dir())
    return send_file(
        output,
        mimetype=mimetype,
        as_attachment=True,
        download_name=Path(output).name,
    )


@dashboard.route("/health")
def health():
    """Return a simple JSON health response."""
    return jsonify({"status": "ok", "scans": get_db().get_stats()["total_scans"]})
