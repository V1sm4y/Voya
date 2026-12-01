"""Scan orchestration: crawl, execute modules, score findings and persist results."""

from __future__ import annotations

import traceback
from typing import Any, Callable

from shieldscan.checks import (
    access_control,
    authentication,
    cryptographic_failures,
    injection,
    misconfiguration,
)
from shieldscan.checks.base import ScanContext
from shieldscan.config import MODULE_LABELS
from shieldscan.core.crawler import Crawler
from shieldscan.core.models import CrawlResult, Finding, ScanConfig
from shieldscan.core.requester import SafeRequester
from shieldscan.core.scope import Scope
from shieldscan.database.db import Database
from shieldscan.scoring.severity import score_finding, severity_counts

MODULE_RUNNERS: dict[str, Callable[[ScanContext], list[Finding]]] = {
    "access_control": access_control.run,
    "cryptographic_failures": cryptographic_failures.run,
    "injection": injection.run,
    "misconfiguration": misconfiguration.run,
    "authentication": authentication.run,
}


class ScannerEngine:
    """Runs one scan and writes all results to persistent storage."""

    def __init__(self, db: Database, scan_id: str, config: ScanConfig) -> None:
        self.db = db
        self.scan_id = scan_id
        self.config = config
        self.module_errors: dict[str, str] = {}
        self.findings: list[Finding] = []
        self.crawl: CrawlResult | None = None

    def run(self) -> None:
        """Execute the full scan; never raises for module or network failures."""
        try:
            self.db.update_scan(
                self.scan_id, status="running", progress=5, message="Validating target scope"
            )
            scope = Scope(self.config.target_url, allow_private=True)
            requester = SafeRequester(scope, self.config)

            self.db.update_scan(
                self.scan_id, progress=12, message="Crawling authorized target"
            )
            crawler = Crawler(scope, requester, self.config.max_depth, self.config.max_pages)
            self.crawl = crawler.crawl(self.config.target_url)
            for endpoint in self.crawl.endpoints:
                self.db.add_endpoint(self.scan_id, endpoint.model_dump(mode="json"))
            for blocked in self.crawl.blocked_redirects:
                self.db.update_scan(
                    self.scan_id,
                    message=f"Blocked redirect outside scope: {blocked['to'][:120]}",
                )
            self.db.update_scan(
                self.scan_id,
                progress=35,
                message=f"Crawled {len(self.crawl.endpoints)} endpoint(s)",
            )

            ctx = ScanContext(
                config=self.config,
                scope=scope,
                requester=requester,
                crawl=self.crawl,
                scan_id=self.scan_id,
                progress=lambda message: self.db.update_scan(
                    self.scan_id, message=message[:240]
                ),
            )

            total_modules = len(self.config.enabled_modules)
            seen_ids: set[str] = set()
            for index, module in enumerate(self.config.enabled_modules, start=1):
                label = MODULE_LABELS.get(module, module)
                self.db.update_scan(
                    self.scan_id,
                    progress=35 + int(55 * (index - 1) / max(total_modules, 1)),
                    message=f"Running {label}",
                )
                try:
                    module_findings = MODULE_RUNNERS[module](ctx)
                except Exception as exc:
                    self.module_errors[module] = f"{type(exc).__name__}: {exc}"
                    self.db.update_scan(
                        self.scan_id,
                        message=f"{label} failed: {type(exc).__name__}: {str(exc)[:120]}",
                        module_errors=self.module_errors,
                    )
                    continue
                for finding in module_findings:
                    score_finding(finding, self.config.exposure)
                    if finding.id in seen_ids:
                        continue
                    seen_ids.add(finding.id)
                    self.db.add_finding(self.scan_id, finding)
                    self.findings.append(finding)
                self.db.update_scan(
                    self.scan_id,
                    totals=severity_counts(self.findings),
                    module_errors=self.module_errors,
                    message=f"Completed {label}",
                )

            self.db.update_scan(
                self.scan_id,
                status="completed",
                progress=100,
                message=(
                    f"Scan complete: {len(self.findings)} finding(s)"
                    + (f", {len(self.module_errors)} module error(s)" if self.module_errors else "")
                ),
                totals=severity_counts(self.findings),
                module_errors=self.module_errors,
                finished=True,
            )
        except Exception as exc:
            self.db.update_scan(
                self.scan_id,
                status="failed",
                progress=100,
                message=f"Scan failed: {type(exc).__name__}: {str(exc)[:240]}",
                totals=severity_counts(self.findings),
                module_errors=self.module_errors,
                finished=True,
            )
            if self.config.enabled_modules and not self.module_errors:
                self.module_errors["engine"] = traceback.format_exc(limit=3)[-800:]
                self.db.update_scan(
                    self.scan_id, module_errors=self.module_errors
                )


def start_scan(db: Database, scan_id: str, config: ScanConfig) -> ScannerEngine:
    """Create and run an engine (caller decides thread/process execution)."""
    engine = ScannerEngine(db, scan_id, config)
    engine.run()
    return engine
