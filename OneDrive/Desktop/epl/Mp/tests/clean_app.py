"""Small hardened application used for negative-detection tests."""

from __future__ import annotations

from flask import Flask, Response, request
from markupsafe import escape


def create_clean_app() -> Flask:
    """Create an application that should produce few or no security findings."""
    app = Flask(__name__)

    @app.after_request
    def secure_headers(response: Response) -> Response:
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; object-src 'none'"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.route("/")
    def index() -> str:
        return "<html><title>Clean Lab</title><body><h1>Clean Lab</h1><a href='/safe'>Safe</a></body></html>"

    @app.route("/safe")
    def safe() -> str:
        query = request.args.get("q", "")
        return f"<html><title>Safe</title><body>{escape(query)}</body></html>"

    @app.route("/admin")
    def admin() -> Response:
        return Response("Forbidden", status=403)

    return app
