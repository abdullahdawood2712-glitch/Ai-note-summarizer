import functools
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from . import db as database
from .export import FORMATS
from .extract import ExtractionError, extract_file, extract_pasted
from .summarize import EngineUnavailable, summarize

_DUMMY_HASH = generate_password_hash("not-a-real-password")


def _secret_key(folder):
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = Path(folder) / "secret_key"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
        path.chmod(0o600)
    return path.read_text()


def create_app(config=None):
    app = Flask(__name__, instance_relative_config=True)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    app.config.update(
        DATABASE=str(Path(app.instance_path) / "notes.db"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
        MAX_FORM_MEMORY_SIZE=2 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE") == "1",
        PERMANENT_SESSION_LIFETIME=60 * 60 * 8,
    )
    app.config.update(config or {})
    app.config.setdefault("SECRET_KEY", None)
    app.config["SECRET_KEY"] = app.config["SECRET_KEY"] or _secret_key(app.instance_path)
    database.init_app(app)
    failures = {}  # (ip, username) -> timestamps; in memory, single process only

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return session["csrf"]

    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def protect_and_load_user():
        if request.method == "POST":
            sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
            if not hmac.compare_digest(sent.encode(), session.get("csrf", "").encode() or b"-"):
                abort(400, "Your session expired. Reload the page and try again.")
        g.user = None
        if "user_id" in session:
            g.user = database.get_db().execute(
                "SELECT id, username FROM users WHERE id = ?", (session["user_id"],)).fetchone()

    @app.after_request
    def security_headers(response):
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if g.get("user"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def login_required(view):
        @functools.wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                if request.path.startswith("/api/"):
                    return jsonify(error="Please log in again."), 401
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    def own_document(doc_id):
        """Every document access goes through here. Other users' ids give 404."""
        row = database.get_db().execute(
            "SELECT * FROM documents WHERE id = ? AND user_id = ?",
            (doc_id, g.user["id"])).fetchone()
        if row is None:
            abort(404)
        return row

    def sign_in(user_id):
        session.clear()
        session["user_id"] = user_id
        session.permanent = True

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if not re.fullmatch(r"[A-Za-z0-9_]{3,30}", username):
                flash("Username: 3-30 letters, digits or underscores.")
            elif not 8 <= len(password) <= 128:
                flash("Password must be 8-128 characters.")
            elif password != request.form.get("confirm"):
                flash("Passwords do not match.")
            else:
                try:
                    with database.get_db() as db:
                        cur = db.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                                         (username, generate_password_hash(password)))
                    sign_in(cur.lastrowid)
                    return redirect(url_for("dashboard"))
                except sqlite3.IntegrityError:
                    flash("That username is taken.")
        return render_template("auth.html", mode="register")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            key = (request.remote_addr, username.lower())
            recent = [t for t in failures.get(key, []) if time.time() - t < 300]
            if len(recent) >= 5:
                flash("Too many failed attempts. Wait five minutes.")
                return render_template("auth.html", mode="login"), 429
            user = database.get_db().execute(
                "SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            valid = check_password_hash(user["password_hash"] if user else _DUMMY_HASH,
                                        request.form.get("password", ""))
            if user and valid:
                failures.pop(key, None)
                sign_in(user["id"])
                return redirect(url_for("dashboard"))
            failures[key] = recent + [time.time()]
            flash("Wrong username or password.")
        return render_template("auth.html", mode="login")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.get("/")
    @login_required
    def dashboard():
        rows = database.get_db().execute(
            "SELECT id, title, created_at FROM documents WHERE user_id = ? AND saved = 1 "
            "ORDER BY id DESC", (g.user["id"],)).fetchall()
        return render_template("dashboard.html", documents=rows)

    @app.get("/workspace")
    @login_required
    def workspace():
        return render_template("workspace.html")

    def read_input():
        upload = request.files.get("file")
        if upload and upload.filename:
            name = upload.filename.replace("\\", "/").rsplit("/", 1)[-1]
            return name[:120], extract_file(name, upload.read())
        return "Pasted text", extract_pasted(request.form.get("text", ""))

    @app.post("/api/preview")
    @login_required
    def preview():
        try:
            name, text = read_input()
        except ExtractionError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(title=name, text=text, words=len(text.split()))

    @app.post("/api/summarize")
    @login_required
    def api_summarize():
        try:
            name, text = read_input()
            result = summarize(text, request.form.get("length", "medium"),
                               request.form.get("style", "bullets"),
                               request.form.get("engine", "extractive"))
        except EngineUnavailable as exc:
            return jsonify(error=str(exc)), 503
        except ValueError as exc:  # includes ExtractionError
            return jsonify(error=str(exc)), 400
        title = request.form.get("title", "").strip()[:120] or name
        with database.get_db() as db:
            db.execute("DELETE FROM documents WHERE user_id = ? AND saved = 0", (g.user["id"],))
            cur = db.execute(
                "INSERT INTO documents (user_id, title, source_text, result_json) VALUES (?, ?, ?, ?)",
                (g.user["id"], title, text, json.dumps(result)))
        return jsonify(id=cur.lastrowid, title=title, text=text, words=len(text.split()), result=result)

    @app.post("/api/documents/<int:doc_id>/save")
    @login_required
    def save(doc_id):
        own_document(doc_id)
        with database.get_db() as db:
            db.execute("UPDATE documents SET saved = 1 WHERE id = ? AND user_id = ?",
                       (doc_id, g.user["id"]))
        return jsonify(saved=True)

    @app.get("/documents/<int:doc_id>")
    @login_required
    def view(doc_id):
        row = own_document(doc_id)
        return render_template("view.html", doc=row, result=json.loads(row["result_json"]))

    @app.post("/documents/<int:doc_id>/delete")
    @login_required
    def delete(doc_id):
        own_document(doc_id)
        with database.get_db() as db:
            db.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (doc_id, g.user["id"]))
        flash("Summary deleted.")
        return redirect(url_for("dashboard"))

    @app.get("/documents/<int:doc_id>/export/<fmt>")
    @login_required
    def export(doc_id, fmt):
        row = own_document(doc_id)
        if fmt not in FORMATS:
            abort(404)
        build, mimetype = FORMATS[fmt]
        data = build(row["title"], json.loads(row["result_json"]))
        stem = re.sub(r"[^\w\- ]", "_", row["title"].rsplit(".", 1)[0]).strip() or "summary"
        return send_file(io.BytesIO(data), mimetype=mimetype, as_attachment=True,
                         download_name=f"{stem}.{fmt}")

    @app.errorhandler(413)
    def too_large(_error):
        message = "Upload is too large (limit 10 MB of files, 2 MB of pasted text)."
        if request.path.startswith("/api/"):
            return jsonify(error=message), 413
        return message, 413

    return app
