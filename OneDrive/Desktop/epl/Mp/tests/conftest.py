"""Shared pytest fixtures for local, loopback-only scanner validation."""

from __future__ import annotations

import threading
from typing import Any, Callable, Iterator

import pytest
from werkzeug.serving import make_server

from shieldscan.checks.base import ScanContext
from shieldscan.core.crawler import Crawler
from shieldscan.core.models import CrawlResult, ScanConfig
from shieldscan.core.requester import SafeRequester
from shieldscan.core.scope import Scope
from tests.clean_app import create_clean_app
from tests.vulnerable_app import create_app


def start_local_server(app: Any) -> Iterator[str]:
    """Serve an app on an ephemeral loopback port for the duration of a test."""
    server = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        thread.join(timeout=2)


@pytest.fixture(scope="session")
def vulnerable_url() -> Iterator[str]:
    """URL of the intentionally vulnerable local test application."""
    yield from start_local_server(create_app())


@pytest.fixture(scope="session")
def clean_url() -> Iterator[str]:
    """URL of the hardened local test application."""
    yield from start_local_server(create_clean_app())


@pytest.fixture
def config_factory() -> Callable[..., ScanConfig]:
    """Build validated scan configurations for tests."""

    def factory(target_url: str, **overrides: Any) -> ScanConfig:
        values: dict[str, Any] = {
            "target_url": target_url,
            "authorization_confirmed": True,
            "request_delay": 0,
            "timeout": 2.0,
            "max_depth": 1,
            "max_pages": 30,
            "max_requests": 300,
            "exposure": "internal",
        }
        values.update(overrides)
        return ScanConfig(**values)

    return factory


@pytest.fixture
def context_factory(config_factory: Callable[..., ScanConfig]) -> Callable[..., ScanContext]:
    """Build a fully crawled ScanContext for direct module testing."""

    def factory(target_url: str, **overrides: Any) -> ScanContext:
        config = config_factory(target_url, **overrides)
        scope = Scope(config.target_url)
        requester = SafeRequester(scope, config)
        crawl = Crawler(scope, requester, config.max_depth, config.max_pages).crawl(
            config.target_url
        )
        return ScanContext(
            config=config,
            scope=scope,
            requester=requester,
            crawl=crawl,
            scan_id="test-scan",
        )

    return factory


@pytest.fixture
def ctx_for_url(config_factory: Callable[..., ScanConfig]) -> Callable[..., ScanContext]:
    """Build a ScanContext with an empty crawl for isolated unit tests."""

    def factory(target_url: str, **overrides: Any) -> ScanContext:
        config = config_factory(target_url, **overrides)
        scope = Scope(config.target_url)
        requester = SafeRequester(scope, config)
        crawl = CrawlResult(seed_url=config.target_url)
        return ScanContext(
            config=config,
            scope=scope,
            requester=requester,
            crawl=crawl,
            scan_id="unit-scan",
        )

    return factory


def titles(findings: list[Any]) -> str:
    """Join finding titles for readable assertion messages."""
    return " | ".join(finding.title for finding in findings)
