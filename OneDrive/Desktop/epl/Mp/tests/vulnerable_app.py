"""Deliberately vulnerable local Flask application used for scanner validation.

This app is intended only for loopback testing in tests. It contains intentional
security weaknesses so that ShieldScan's detectors can be validated end to end.
"""

from __future__ import annotations

import time

from flask import Flask, Response, redirect, request


def create_app() -> Flask:
    """Create the intentional test target application."""
    app = Flask(__name__)

    @app.after_request
    def add_headers(response: Response) -> Response:
        response.headers["X-Powered-By"] = "TestServer/2.4"
        response.headers["Set-Cookie"] = "session=vulnerabletestvalue; Path=/"
        if request.method == "OPTIONS":
            response.headers["Allow"] = "GET, HEAD, OPTIONS, TRACE, PUT"
        return response

    @app.route("/")
    def index() -> str:
        return """
        <html><head><title>Vulnerable Lab</title></head><body>
        <h1>Vulnerable Lab Home</h1>
        <a href='/search?q=hello'>Search</a>
        <a href='/user?id=1'>Profile</a>
        <a href='/admin'>Admin</a>
        <a href='/list/'>Files</a>
        <a href='/login?sessionid=abc123'>Login</a>
        <form action='/login' method='POST'>
          <input name='username' type='text'>
          <input name='password' type='password' minlength='4'>
          <input type='submit' value='Login'>
        </form>
        </body></html>
        """

    @app.route("/search")
    def search() -> str:
        query = request.args.get("q", "")
        return f"<html><title>Search</title><body>Results for: {query}</body></html>"

    @app.route("/user")
    def user() -> str:
        user_id = request.args.get("id", "1")
        if "'" in user_id or "\\" in user_id:
            return "<html><body>You have an error in your SQL syntax near 'input'</body></html>", 500
        return f"<html><title>Profile</title><body>Welcome user {user_id}</body></html>"

    @app.route("/admin")
    def admin() -> str:
        return """<html><title>Admin Dashboard</title><body>
        <h1>Administration Panel - Manage Users</h1>
        <p>System information and user management</p></body></html>"""

    @app.route("/api/users")
    def api_users() -> Response:
        return Response(
            '{"users":[{"id":1,"username":"alice","email":"a@example.com"}]}',
            mimetype="application/json",
        )

    @app.route("/list/")
    def listing() -> str:
        return """<html><title>Index of /list/</title><body><h1>Index of /list/</h1>
        <a href='../'>Parent Directory</a><a href='notes.txt'>notes.txt</a></body></html>"""

    @app.route("/.env")
    def env_file() -> Response:
        return Response(
            "APP_ENV=production\nDB_HOST=localhost\nDB_PASSWORD=supersecretvalue\n",
            mimetype="text/plain",
        )

    @app.route("/login", methods=["GET", "POST"])
    def login() -> str:
        if request.method == "GET":
            return """<html><title>Login</title><body><form action='/login' method='POST'>
            <input name='username'><input name='password' type='password'>
            <input type='submit' value='Login'></form></body></html>"""
        username = request.form.get("username", "")
        if username == "knownuser":
            return "<html><body>Invalid password for your account.</body></html>"
        return "<html><body>User not found. Invalid username.</body></html>"

    @app.route("/config.php.bak")
    def config_backup() -> Response:
        return Response("<?php $DB_PASSWORD = 'backupsecret123'; ?>", mimetype="text/plain")

    @app.route("/slow")
    def slow() -> str:
        time.sleep(0.4)
        return "<html><body>slow response</body></html>"

    @app.route("/redirect-out")
    def redirect_out() -> Response:
        return redirect("http://example.com/outside-scope")

    @app.route("/redirect-internal")
    def redirect_internal() -> Response:
        return redirect("/")

    @app.route("/escaped")
    def escaped() -> str:
        from markupsafe import escape

        query = request.args.get("q", "")
        return f"<html><title>Escaped</title><body>{escape(query)}</body></html>"

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5001, debug=False)
