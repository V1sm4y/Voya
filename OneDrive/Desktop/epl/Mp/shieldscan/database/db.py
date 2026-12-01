"""SQLite persistence for targets, scans, findings, evidence and endpoints."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shieldscan.core.models import Finding


def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def dumps(value: Any) -> str:
    """JSON encoder that tolerates datetimes and enums."""
    return json.dumps(value, default=str, ensure_ascii=False)


class Database:
    """Small thread-safe SQLite wrapper used by the web app and scanner."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS targets (
        id TEXT PRIMARY KEY,
        url TEXT NOT NULL,
        host TEXT NOT NULL,
        first_seen TEXT NOT NULL,
        scan_count INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS scans (
        id TEXT PRIMARY KEY,
        target_id TEXT,
        target_url TEXT NOT NULL,
        host TEXT NOT NULL,
        status TEXT NOT NULL,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        config_json TEXT NOT NULL,
        progress INTEGER NOT NULL DEFAULT 0,
        message TEXT NOT NULL DEFAULT '',
        totals_json TEXT NOT NULL DEFAULT '{}',
        module_errors_json TEXT NOT NULL DEFAULT '{}',
        exposure TEXT NOT NULL DEFAULT 'internal'
    );
    CREATE TABLE IF NOT EXISTS findings (
        id TEXT PRIMARY KEY,
        scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
        target_url TEXT NOT NULL,
        endpoint TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        owasp_category TEXT NOT NULL,
        severity TEXT NOT NULL,
        confidence TEXT NOT NULL,
        status TEXT NOT NULL,
        evidence_json TEXT NOT NULL DEFAULT '[]',
        detection_method TEXT NOT NULL DEFAULT '',
        http_status INTEGER,
        remediation TEXT NOT NULL DEFAULT '',
        timestamp TEXT NOT NULL,
        cwe_json TEXT NOT NULL DEFAULT '[]',
        score REAL NOT NULL DEFAULT 0,
        score_explanation TEXT NOT NULL DEFAULT '',
        scoring_factors_json TEXT NOT NULL DEFAULT '{}',
        module TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE IF NOT EXISTS evidence (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        finding_id TEXT NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
        scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        content_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS endpoints (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
        url TEXT NOT NULL,
        method TEXT NOT NULL DEFAULT 'GET',
        status_code INTEGER,
        content_type TEXT NOT NULL DEFAULT '',
        title TEXT NOT NULL DEFAULT '',
        depth INTEGER NOT NULL DEFAULT 0,
        source TEXT NOT NULL DEFAULT 'seed',
        error TEXT NOT NULL DEFAULT '',
        discovered_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_scans_started ON scans(started_at DESC);
    CREATE INDEX IF NOT EXISTS idx_findings_scan ON findings(scan_id);
    CREATE INDEX IF NOT EXISTS idx_findings_severity ON findings(severity);
    CREATE INDEX IF NOT EXISTS idx_endpoints_scan ON endpoints(scan_id);
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(Path(path).resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(self.SCHEMA)
            self._connection.commit()

    def close(self) -> None:
        """Close the underlying connection."""
        with self._lock:
            self._connection.close()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._connection.execute(sql, params)
            self._connection.commit()
            return cursor

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._connection.execute(sql, params).fetchall())

    def ensure_target(self, url: str, host: str) -> str:
        """Return an existing target id or create a new target record."""
        rows = self._query("SELECT id FROM targets WHERE url = ?", (url,))
        if rows:
            return str(rows[0]["id"])
        target_id = uuid.uuid4().hex[:16]
        self._execute(
            "INSERT INTO targets (id, url, host, first_seen, scan_count) VALUES (?, ?, ?, ?, 0)",
            (target_id, url, host, now_iso()),
        )
        return target_id

    def create_scan(
        self, target_url: str, host: str, config: dict[str, Any], exposure: str
    ) -> str:
        """Create a new immutable scan record; existing scans are never overwritten."""
        scan_id = f"scan-{uuid.uuid4().hex[:12]}"
        target_id = self.ensure_target(target_url, host)
        self._execute(
            """INSERT INTO scans
               (id, target_id, target_url, host, status, started_at, config_json,
                progress, message, totals_json, module_errors_json, exposure)
               VALUES (?, ?, ?, ?, 'queued', ?, ?, 0, 'Queued', '{}', '{}', ?)""",
            (scan_id, target_id, target_url, host, now_iso(), dumps(config), exposure),
        )
        self._execute(
            "UPDATE targets SET scan_count = scan_count + 1 WHERE id = ?", (target_id,)
        )
        return scan_id

    def update_scan(
        self,
        scan_id: str,
        *,
        status: str | None = None,
        progress: int | None = None,
        message: str | None = None,
        totals: dict[str, int] | None = None,
        module_errors: dict[str, str] | None = None,
        finished: bool = False,
    ) -> None:
        """Update mutable scan state (status/progress only)."""
        assignments: list[str] = []
        values: list[Any] = []
        for column, value in (
            ("status", status),
            ("progress", progress),
            ("message", message),
            ("totals_json", dumps(totals) if totals is not None else None),
            (
                "module_errors_json",
                dumps(module_errors) if module_errors is not None else None,
            ),
        ):
            if value is not None:
                assignments.append(f"{column} = ?")
                values.append(value)
        if finished:
            assignments.append("finished_at = ?")
            values.append(now_iso())
        if not assignments:
            return
        values.append(scan_id)
        self._execute(
            f"UPDATE scans SET {', '.join(assignments)} WHERE id = ?", tuple(values)
        )

    @staticmethod
    def _scan_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["config"] = json.loads(data.pop("config_json"))
        data["totals"] = json.loads(data.pop("totals_json"))
        data["module_errors"] = json.loads(data.pop("module_errors_json"))
        return data

    def get_scan(self, scan_id: str) -> dict[str, Any] | None:
        """Return one scan record or None."""
        rows = self._query("SELECT * FROM scans WHERE id = ?", (scan_id,))
        return self._scan_from_row(rows[0]) if rows else None

    def list_scans(self, limit: int = 50) -> list[dict[str, Any]]:
        """List scans newest first."""
        rows = self._query("SELECT * FROM scans ORDER BY started_at DESC LIMIT ?", (limit,))
        return [self._scan_from_row(row) for row in rows]

    def list_targets(self) -> list[dict[str, Any]]:
        """List known targets."""
        return [dict(row) for row in self._query("SELECT * FROM targets ORDER BY first_seen DESC")]

    def add_finding(self, scan_id: str, finding: Finding) -> None:
        """Persist one finding plus each evidence item."""
        payload = finding.model_dump(mode="json")
        self._execute(
            """INSERT OR REPLACE INTO findings
               (id, scan_id, target_url, endpoint, title, description, owasp_category,
                severity, confidence, status, evidence_json, detection_method,
                http_status, remediation, timestamp, cwe_json, score,
                score_explanation, scoring_factors_json, module)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                payload["id"],
                scan_id,
                payload["target_url"],
                payload["endpoint"],
                payload["title"],
                payload["description"],
                payload["owasp_category"],
                payload["severity"],
                payload["confidence"],
                payload["status"],
                dumps(payload["evidence"]),
                payload["detection_method"],
                payload["http_status"],
                payload["remediation"],
                payload["timestamp"],
                dumps(payload["cwe"]),
                payload["score"],
                payload["score_explanation"],
                dumps(payload["scoring_factors"]),
                payload["module"],
            ),
        )
        for item in payload["evidence"]:
            self._execute(
                """INSERT INTO evidence
                   (finding_id, scan_id, kind, content_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    payload["id"],
                    scan_id,
                    item["kind"],
                    dumps(item),
                    now_iso(),
                ),
            )

    @staticmethod
    def _finding_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["evidence"] = json.loads(data.pop("evidence_json"))
        data["cwe"] = json.loads(data.pop("cwe_json"))
        data["scoring_factors"] = json.loads(data.pop("scoring_factors_json"))
        return data

    def get_findings(
        self,
        scan_id: str | None = None,
        *,
        severity: str | None = None,
        category: str | None = None,
        endpoint: str | None = None,
        search: str | None = None,
        status: str | None = None,
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        """Query findings with optional filters."""
        where: list[str] = []
        params: list[Any] = []
        if scan_id:
            where.append("scan_id = ?")
            params.append(scan_id)
        if severity:
            where.append("severity = ?")
            params.append(severity)
        if category:
            where.append("owasp_category LIKE ?")
            params.append(f"{category}%")
        if endpoint:
            where.append("endpoint LIKE ?")
            params.append(f"%{endpoint}%")
        if status:
            where.append("status = ?")
            params.append(status)
        if search:
            where.append("(title LIKE ? OR description LIKE ? OR endpoint LIKE ?)")
            params.extend([f"%{search}%"] * 3)
        sql = "SELECT * FROM findings"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY score DESC, timestamp DESC LIMIT ?"
        params.append(limit)
        return [self._finding_from_row(row) for row in self._query(sql, tuple(params))]

    def get_finding(self, finding_id: str) -> dict[str, Any] | None:
        """Return a single finding with evidence."""
        rows = self._query("SELECT * FROM findings WHERE id = ?", (finding_id,))
        return self._finding_from_row(rows[0]) if rows else None

    def get_evidence(self, finding_id: str) -> list[dict[str, Any]]:
        """Return persisted evidence rows for a finding."""
        rows = self._query(
            "SELECT * FROM evidence WHERE finding_id = ? ORDER BY id", (finding_id,)
        )
        result = []
        for row in rows:
            data = dict(row)
            data["content"] = json.loads(data.pop("content_json"))
            result.append(data)
        return result

    def add_endpoint(self, scan_id: str, endpoint: dict[str, Any]) -> None:
        """Persist a discovered endpoint."""
        self._execute(
            """INSERT INTO endpoints
               (scan_id, url, method, status_code, content_type, title, depth,
                source, error, discovered_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                scan_id,
                endpoint["url"],
                endpoint.get("method", "GET"),
                endpoint.get("status_code"),
                endpoint.get("content_type", ""),
                endpoint.get("title", ""),
                endpoint.get("depth", 0),
                endpoint.get("source", "link"),
                endpoint.get("error", ""),
                endpoint.get("discovered_at", now_iso()),
            ),
        )

    def get_endpoints(self, scan_id: str) -> list[dict[str, Any]]:
        """Return endpoints discovered during a scan."""
        return [
            dict(row)
            for row in self._query(
                "SELECT * FROM endpoints WHERE scan_id = ? ORDER BY depth, url", (scan_id,)
            )
        ]

    def get_stats(self) -> dict[str, Any]:
        """Return dashboard aggregate statistics derived from stored data."""
        scans = self._query("SELECT COUNT(*) AS n FROM scans")[0]["n"]
        findings = self._query("SELECT COUNT(*) AS n FROM findings")[0]["n"]
        severity_rows = self._query(
            "SELECT severity, COUNT(*) AS n FROM findings GROUP BY severity"
        )
        category_rows = self._query(
            "SELECT owasp_category, COUNT(*) AS n FROM findings GROUP BY owasp_category"
        )
        status_rows = self._query(
            "SELECT status, COUNT(*) AS n FROM findings GROUP BY status"
        )
        return {
            "total_scans": int(scans),
            "total_findings": int(findings),
            "severity": {row["severity"]: int(row["n"]) for row in severity_rows},
            "categories": {row["owasp_category"]: int(row["n"]) for row in category_rows},
            "status": {row["status"]: int(row["n"]) for row in status_rows},
        }

    def scan_report_data(self, scan_id: str) -> dict[str, Any] | None:
        """Bundle everything needed for a report from persisted records."""
        scan = self.get_scan(scan_id)
        if not scan:
            return None
        return {
            "scan": scan,
            "findings": self.get_findings(scan_id),
            "endpoints": self.get_endpoints(scan_id),
            "stats": self.get_stats(),
        }
