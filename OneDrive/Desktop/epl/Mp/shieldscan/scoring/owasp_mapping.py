"""OWASP 2021 category and CWE reference data."""

from __future__ import annotations

from shieldscan.core.models import OWASPCategory

CATEGORY_LABELS: dict[OWASPCategory, str] = {
    category: category.value for category in OWASPCategory
}

CATEGORY_SHORT: dict[OWASPCategory, str] = {
    OWASPCategory.A01: "A01",
    OWASPCategory.A02: "A02",
    OWASPCategory.A03: "A03",
    OWASPCategory.A05: "A05",
    OWASPCategory.A07: "A07",
}

CATEGORY_COLORS: dict[OWASPCategory, str] = {
    OWASPCategory.A01: "#f59e0b",
    OWASPCategory.A02: "#8b5cf6",
    OWASPCategory.A03: "#ef4444",
    OWASPCategory.A05: "#06b6d4",
    OWASPCategory.A07: "#10b981",
}

MODULE_CATEGORY: dict[str, OWASPCategory] = {
    "access_control": OWASPCategory.A01,
    "cryptographic_failures": OWASPCategory.A02,
    "injection": OWASPCategory.A03,
    "misconfiguration": OWASPCategory.A05,
    "authentication": OWASPCategory.A07,
}

CWE_BY_CHECK: dict[str, list[str]] = {
    "forced_browsing": ["CWE-284", "CWE-862"],
    "idor_parameter": ["CWE-639"],
    "authorization_pair": ["CWE-639", "CWE-862"],
    "plaintext_transport": ["CWE-319"],
    "tls_certificate": ["CWE-295"],
    "sensitive_form_http": ["CWE-319"],
    "insecure_cookie_secure": ["CWE-614"],
    "sensitive_data_response": ["CWE-200", "CWE-312"],
    "sql_error": ["CWE-89"],
    "sql_differential": ["CWE-89"],
    "xss_html": ["CWE-79"],
    "xss_attribute": ["CWE-79"],
    "xss_script": ["CWE-79"],
    "security_header": ["CWE-693"],
    "weak_csp": ["CWE-1021"],
    "cookie_flags": ["CWE-1004", "CWE-1275"],
    "directory_listing": ["CWE-548"],
    "sensitive_file": ["CWE-538"],
    "verbose_banner": ["CWE-200"],
    "http_methods": ["CWE-650"],
    "login_form": ["CWE-1188"],
    "username_enumeration": ["CWE-204"],
    "weak_password_policy": ["CWE-521"],
    "lockout_observation": ["CWE-307"],
    "session_id_in_url": ["CWE-598"],
    "basic_auth_http": ["CWE-319"],
}


def cwe_for(check_key: str) -> list[str]:
    """Return CWE identifiers for a check key."""
    return list(CWE_BY_CHECK.get(check_key, ["CWE-1035"]))
