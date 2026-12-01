"""Central configuration defaults for ShieldScan.

All values here are safe-by-default. Nothing in this module performs network
activity; it only describes limits and check lists consumed by the scanner.
"""

from __future__ import annotations

from typing import Final

MODULES: Final[tuple[str, ...]] = (
    "access_control",
    "cryptographic_failures",
    "injection",
    "misconfiguration",
    "authentication",
)

MODULE_LABELS: Final[dict[str, str]] = {
    "access_control": "A01 - Broken Access Control",
    "cryptographic_failures": "A02 - Cryptographic Failures",
    "injection": "A03 - Injection",
    "misconfiguration": "A05 - Security Misconfiguration",
    "authentication": "A07 - Identification and Authentication Failures",
}

DEFAULT_FORCED_PATHS: Final[tuple[str, ...]] = (
    "/admin",
    "/admin/",
    "/administrator",
    "/administrator/",
    "/admin/login",
    "/manage",
    "/management",
    "/dashboard",
    "/internal",
    "/private",
    "/backup",
    "/backups",
    "/uploads",
    "/uploads/",
    "/api/admin",
    "/api/users",
    "/api/v1/users",
    "/actuator",
    "/actuator/env",
    "/phpmyadmin",
    "/wp-admin",
    "/wp-login.php",
    "/console",
    "/debug",
    "/metrics",
)

DEFAULT_SENSITIVE_FILES: Final[tuple[str, ...]] = (
    "/.env",
    "/.git/config",
    "/.git/HEAD",
    "/.svn/entries",
    "/config.php",
    "/config.php.bak",
    "/configuration.php",
    "/web.config",
    "/web.config.bak",
    "/wp-config.php",
    "/wp-config.php.bak",
    "/application.yml",
    "/application.properties",
    "/docker-compose.yml",
    "/Dockerfile",
    "/server.key",
    "/private.key",
    "/backup.sql",
    "/dump.sql",
    "/.htaccess",
    "/crossdomain.xml",
)

DEFAULT_USER_AGENT: Final[str] = (
    "ShieldScan/1.0 (authorized security testing; +https://owasp.org/)"
)

DEFAULT_TIMEOUT: Final[float] = 5.0
DEFAULT_DELAY: Final[float] = 0.2
DEFAULT_MAX_DEPTH: Final[int] = 2
DEFAULT_MAX_PAGES: Final[int] = 60
DEFAULT_MAX_REQUESTS: Final[int] = 400
DEFAULT_MAX_REDIRECTS: Final[int] = 3
DEFAULT_AUTH_ATTEMPT_LIMIT: Final[int] = 2
import os as _os

_IS_VERCEL = bool(_os.environ.get("VERCEL"))
DEFAULT_DATABASE_PATH: Final[str] = "/tmp/shieldscan.db" if _IS_VERCEL else "data/shieldscan.db"
DEFAULT_REPORT_DIR: Final[str] = "/tmp/reports" if _IS_VERCEL else "data/reports"
