"""HTML report generation from persisted scan records."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from shieldscan.reporting.base import build_report_context, ensure_report_dir

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_ENVIRONMENT = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


def render_html(data: dict) -> str:
    """Render a standalone HTML report without writing it to disk."""
    template = _ENVIRONMENT.get_template("report.html")
    return template.render(**build_report_context(data))


def generate_html_report(data: dict, output_dir: str | Path) -> str:
    """Write an HTML report and return its absolute path."""
    directory = ensure_report_dir(output_dir)
    output = directory / f"shieldscan-{data['scan']['id']}.html"
    output.write_text(render_html(data), encoding="utf-8")
    return str(output.resolve())
