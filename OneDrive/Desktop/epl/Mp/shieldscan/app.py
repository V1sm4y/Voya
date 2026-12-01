"""ShieldScan Flask application factory."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask

from shieldscan.config import DEFAULT_DATABASE_PATH, DEFAULT_REPORT_DIR
from shieldscan.database.db import Database


def create_app(config: dict | None = None) -> Flask:
    """Create and configure the ShieldScan web application."""
    root = Path(__file__).resolve().parent.parent
    app = Flask(__name__, template_folder="dashboard/templates", static_folder="dashboard/static")
    is_vercel = bool(os.environ.get("VERCEL"))
    db_default = DEFAULT_DATABASE_PATH if is_vercel else str(root / DEFAULT_DATABASE_PATH)
    report_default = DEFAULT_REPORT_DIR if is_vercel else str(root / DEFAULT_REPORT_DIR)
    app.config.update(
        SECRET_KEY=os.environ.get("SHIELDSCAN_SECRET_KEY", "shieldscan-local-development-key"),
        SHIELDSCAN_DB=os.environ.get("SHIELDSCAN_DB", db_default),
        SHIELDSCAN_REPORT_DIR=os.environ.get("SHIELDSCAN_REPORT_DIR", report_default),
    )
    if config:
        app.config.update(config)

    database = Database(app.config["SHIELDSCAN_DB"])
    app.extensions["shieldscan_db"] = database

    from shieldscan.dashboard.routes import dashboard

    app.register_blueprint(dashboard)
    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
