# ShieldScan

ShieldScan is a modular, authorized-only web application vulnerability scanner with a real Flask
dashboard, SQLite persistence, explainable severity scoring and HTML/JSON/CSV reporting.

It is built for security engineers who need evidence they can verify. Findings are classified as
`verified`, `potential` or `informational`; a 200 response is never treated as proof of an
access-control flaw, and no destructive payloads, exploitation, credential stuffing, password
spraying, brute force or browser/JavaScript execution are performed.

## Legal and ethical scope

Use ShieldScan only against targets you own or have explicit written authorization to test.
The web interface requires an authorization checkbox for every scan. Requests are restricted to
the target host and effective port; external redirects are blocked by default and never followed.

## Features

| Area | What is implemented |
| --- | --- |
| Crawler | URL normalization, single-host/effective-port scope enforcement, depth limits, duplicate prevention, internal link extraction, form/input extraction, headers/cookies, status codes, timings, timeouts, rate limiting and request caps. Redirects are handled manually and validated against scope. |
| A01 Broken Access Control | Configurable forced browsing with content-based false-positive filtering, sensitive-route exposure, informational IDOR parameter identification, and controlled comparison of two explicitly configured test-account cookies on one test resource. |
| A02 Cryptographic Failures | Plaintext HTTP detection, TLS certificate verification/expiry/version inspection using Python `ssl`, credential forms over HTTP, `Secure` cookie checks, sensitive URL parameters, and redacted detection of exposed keys/tokens/secrets in responses. |
| A03 Injection | Error-based SQL injection detection via benign probes and baseline comparison, conservative response-differential analysis, and context-aware reflected XSS detection with inert markers (no JavaScript execution, no destructive SQL). |
| A05 Security Misconfiguration | Missing/weak CSP, framing protection, `nosniff`, HSTS, HttpOnly/SameSite cookie flags, directory listing, configurable sensitive/backup file probes with content signatures, verbose banners and safe OPTIONS-based method discovery. |
| A07 Authentication Failures | Login form identification, observable password-policy indicators, session identifiers in URLs, Basic-over-HTTP detection, username-enumeration comparison using at most two explicitly configured requests, and an explicit *no conclusion* observation about lockout. |
| Scoring | Weighted, documented model over impact, exploitability, confidence, evidence quality and exposure. Suspected findings are capped at High; observations are always Informational. |
| Storage | SQLite tables for targets, scans, configuration, findings, evidence, endpoints and timestamps. Every scan gets a new immutable record. |
| Dashboard | Dark, responsive Flask UI with real overview statistics, scan creation, live progress polling, scan details, endpoint lists, filtered findings, finding details and report downloads. |
| Reports | Standalone HTML assessment report, full JSON export and flattened CSV finding export, all generated from persisted database records. |

## Architecture

```
shieldscan/
├── app.py                    Flask application factory
├── config.py                 Safe defaults, module names, path lists
├── core/
│   ├── models.py             Pydantic models (ScanConfig, Finding, CrawlResult, ...)
│   ├── scope.py              URL normalization + strict scope enforcement
│   ├── requester.py          Rate-limited HTTP client, manual redirect handling
│   ├── crawler.py            Depth-limited crawler, link and form extraction
│   └── engine.py             Orchestration, per-module error isolation, persistence
├── checks/
│   ├── base.py               Shared context, evidence helpers, similarity
│   ├── access_control.py     A01
│   ├── cryptographic_failures.py A02
│   ├── injection.py          A03
│   ├── misconfiguration.py   A05
│   └── authentication.py     A07
├── scoring/
│   ├── severity.py           Weighted severity engine
│   └── owasp_mapping.py      OWASP/CWE reference data
├── database/db.py            SQLite schema and queries
├── reporting/                HTML, JSON, CSV exporters + HTML template
├── dashboard/                Routes, Jinja2 templates, CSS/JS
├── data/                     SQLite database and generated reports (runtime)
└── tests/                    Pytest suite + local vulnerable/clean Flask apps
```

## Installation

Python 3.11+ is required.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Launch

```bash
python -m shieldscan.app
```

Open <http://127.0.0.1:5000>. The app binds to loopback by default. The database is created
automatically at `data/shieldscan.db`; reports are written to `data/reports/`.

Environment overrides:

| Variable | Purpose |
| --- | --- |
| `SHIELDSCAN_SECRET_KEY` | Flask secret key (set to a random value outside local labs) |
| `SHIELDSCAN_DB` | Database path override (also used by tests) |
| `SHIELDSCAN_REPORT_DIR` | Report output directory override |

## Usage

1. Open **New scan**.
2. Enter an authorized target such as `http://127.0.0.1:5001/`.
3. Check the authorization confirmation.
4. Select modules, exposure assumption, crawl depth, delay and request limits.
5. Optionally supply owned test credentials for A07 (disabled by default).
6. Start the scan and watch real progress on the scan detail page.
7. Review findings, then generate an HTML/JSON/CSV report.

The **Findings** page filters by severity, OWASP category, status, endpoint and free-text search.
Every finding links to its request/response evidence, detection method, score explanation, CWE
mapping and remediation.

### Authorized comparison pairs (A01)

To test authorization differences without guessing credentials, supply a JSON list in the scan
form:

```json
[
  {
    "url": "http://127.0.0.1:8080/account/1",
    "cookie_a": {"session": "ownedUserAToken"},
    "cookie_b": {"session": "ownedUserBToken"}
  }
]
```

ShieldScan issues exactly two GET requests with the supplied cookies and compares status and
body similarity. It never logs in, guesses accounts or follows links using those cookies.

## Local test environments

### Built-in vulnerable lab (used by the automated tests)

```bash
python -m tests.vulnerable_app
# serves http://127.0.0.1:5001/
```

This app intentionally contains reflected XSS, error-based SQL indicators, an exposed admin
route, a directory listing, `.env` and backup config files, missing security headers, a weak
password hint, username-differentiation responses, a session ID in the URL and verbose banners.
It is for loopback validation only.

### DVWA

```bash
docker run --rm -p 127.0.0.1:8081:80 vulnerabilityresearch/dvwa
```

Open <http://127.0.0.1:8081>, complete the first-run database setup, log in, and set the
security level to **Low** for clearer detection. Use `/` as the ShieldScan target and keep the
crawl depth modest. DVWA requires authentication for most vulnerable pages, so unauthenticated
scans will mainly exercise transport/configuration checks; use an owned test account and
authorization comparison pairs where appropriate.

### OWASP Juice Shop

```bash
docker run --rm -p 127.0.0.1:3000:3000 bkimminich/juice-shop
```

Open <http://127.0.0.1:3000> once to initialize it, then scan that URL. Juice Shop is a
JavaScript-heavy SPA; the crawler intentionally does not execute JavaScript, so API endpoints
discovered from server-rendered HTML will be under-represented. This is documented as a
limitation, not hidden.

## Testing

```bash
python -m pytest -q
```

The suite contains 56 tests covering crawler/scope safety, all five check modules (positive,
negative and false-positive cases), scoring, persistence, reporting, the full engine and the
dashboard routes. Tests start local loopback servers and never contact external hosts.

## Severity model

Each finding carries five factors rated 0-3:

| Factor | Default weight |
| --- | --- |
| Impact | 0.35 |
| Exploitability | 0.25 |
| Confidence | 0.20 |
| Evidence quality | 0.12 |
| Exposure (lab/internal/external) | 0.08 |

The weighted sum is normalized to 0-100. Bands: Critical >=85, High >=65, Medium >=45,
Low >=20, otherwise Informational. `potential` findings are capped at High and
`informational` findings are always Informational. The explanation is stored with the finding
and shown in the dashboard and reports.

## Safety controls

- Explicit authorization confirmation is mandatory.
- Scope is restricted to the target host and effective port; redirects leaving scope are blocked.
- No credentials embedded in URLs; no external requests from checks.
- Safe methods by default: GET, plus a single OPTIONS request for method discovery. POST is used
  only for explicitly configured authentication tests.
- Timeouts, request delay, page limit, request limit and redirect limit are configurable and
  enforced.
- SQL probes are benign tautologies/quote markers; no data extraction, modification or destructive
  statements.
- XSS probes use inert custom tags and quote markers; no JavaScript is executed.
- Authentication checks are off by default and limited to at most three controlled attempts with
  team-owned credentials. Lockout is never claimed from this sample.
- Evidence masks cookie/authorization headers and credential-bearing body parameters; exposed
  secrets in response bodies are redacted.

## Known limitations

- No browser engine: client-side routes, DOM-only XSS and stored/second-order issues are not
  detected.
- No blind/time-based SQL injection detection and no exploitation of any kind.
- Forced browsing and sensitive-file checks are signature-based and can miss custom paths; tune
  the path lists in the scan form.
- TLS checks use Python's default trust store and do not evaluate cipher-suite policy exhaustively.
- Authentication checks are observation-only unless explicitly configured; account lockout,
  MFA and session lifecycle require manual assessment.
- Automated scanning cannot prove absence of vulnerabilities; all `potential` findings need
  manual verification in the authorized environment.
