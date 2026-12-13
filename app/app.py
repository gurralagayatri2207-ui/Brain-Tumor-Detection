"""Session-authenticated research demo for de-identified images."""
import json
import secrets
from contextlib import closing
import threading
from pathlib import Path
from flask import abort
from werkzeug.utils import safe_join
import base64
import os

if os.name == "nt":
    # Conservative defaults for memory-constrained Windows inference.
    for key in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sqlite3
import sys
import uuid
from datetime import datetime
from functools import wraps

import cv2
from flask import (Flask, flash, g, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from data import decode

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(32)
app.config.update(MAX_CONTENT_LENGTH=10 * 1024**2, SESSION_COOKIE_SAMESITE="Lax",
                  SESSION_COOKIE_SECURE=os.getenv("COOKIE_SECURE") == "1",
                  MAX_FORM_PARTS=6, MAX_FORM_MEMORY_SIZE=256 * 1024)
STATE = Path(os.getenv("DATA_DIR", Path(ROOT) / "app"))
UPLOAD_DIR = STATE / "uploads"
DB_PATH = STATE / "brain_tumor.db"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is None:
        from model_utils import load_checkpoint
        _model = load_checkpoint()
    return _model


@app.context_processor
def context():
    return dict(csrf=session.setdefault("csrf", secrets.token_hex(32)))


@app.before_request
def protect():
    if request.content_length and request.content_length > app.config["MAX_CONTENT_LENGTH"]:
        abort(413)
    if request.method != "POST":
        return
    if request.endpoint == "api_predict" and "user_id" not in session:
        abort(401)
    token = request.headers.get("X-CSRF-Token") or request.form.get("csrf", "")
    if not token or not secrets.compare_digest(token.encode(), session.get("csrf", "").encode()):
        abort(403)


@app.after_request
def headers(response):
    response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                             "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"})
    return response


@app.errorhandler(400)
@app.errorhandler(401)
@app.errorhandler(403)
@app.errorhandler(413)
@app.errorhandler(500)
@app.errorhandler(503)
def error(e):
    msg = {400:"Choose a valid JPEG or PNG up to 16 megapixels.", 401:"Login required.",
           403:"Session token invalid. Refresh and retry.", 413:"Request exceeds upload limits.",
           500:"Request failed.", 503:"Model unavailable. Check the configured run."}[e.code]
    if request.path.startswith("/api/"):
        return jsonify(error=msg), e.code
    flash(msg, "error")
    return render_template("index.html" if session.get("user_id") else "login.html", result=None), e.code


# ---------- database ----------
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d:
        d.close()


def init_db():
    with closing(sqlite3.connect(DB_PATH)) as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL, password TEXT NOT NULL, created_at TEXT);
        CREATE TABLE IF NOT EXISTS scans(
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            patient_name TEXT, image_file TEXT, gradcam_file TEXT, label TEXT,
            confidence REAL, probabilities TEXT, created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id));
        """)


def login_required(f):
    @wraps(f)
    def wrapper(*a, **kw):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        return f(*a, **kw)
    return wrapper


# ---------- auth ----------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        if not name or "@" not in email or len(name)>80 or len(email)>254 or not 12 <= len(pw) <= 256:
            flash("Enter a name, a valid email and a password of 12 to 256 characters.", "error")
        else:
            try:
                db().execute("INSERT INTO users(name,email,password,created_at) VALUES(?,?,?,?)",
                             (name, email, generate_password_hash(pw), datetime.now().isoformat()))
                db().commit()
                flash("Account created. Please log in.", "ok")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("An account with this email already exists.", "error")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        user = db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password"], request.form.get("password", "")):
            session.clear()
            session["user_id"], session["name"] = user["id"], user["name"]
            return redirect(url_for("index"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- main pages ----------
def run_prediction():
    f = request.files.get("image")
    if not f or not f.filename:
        abort(400)
    try:
        rgb = decode(f.read(), Path(f.filename).suffix)
    except Exception:
        abort(400)
    try:
        with lock:
            model, classes = get_model()
            from model_utils import predict
            return predict(model, classes, rgb)
    except Exception:
        app.logger.exception("Inference unavailable")
        abort(503)


def png(rgb):
    pixels = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    ok, buf = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError("PNG encoding failed")
    return buf.tobytes()


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    result = None
    if request.method == "POST":
        result = run_prediction()
        stem = uuid.uuid4().hex
        result.update(image_file=stem+".png", gradcam_file=stem+"_cam.png",
                      heatmap=base64.b64encode(png(result["heatmap"])).decode())
        paths = []
        try:
            for key in ("image", "gradcam"):
                path = UPLOAD_DIR / result[key+"_file"]
                paths.append(path)
                path.write_bytes(png(result[key]))
            db().execute(
                "INSERT INTO scans(user_id,patient_name,image_file,gradcam_file,label,confidence,"
                "probabilities,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (session["user_id"], request.form.get("patient", "").strip()[:40] or "-",
                 result["image_file"], result["gradcam_file"], result["label"],
                 result["confidence"], json.dumps(result["probabilities"]),
                 datetime.now().strftime("%Y-%m-%d %H:%M")))
            db().commit()
        except Exception:
            for path in paths:
                path.unlink(missing_ok=True)
            raise
    return render_template("index.html", result=result, info=config.CLASS_INFO,
                           threshold=config.CONFIDENCE_THRESHOLD)


@app.route("/history")
@login_required
def history():
    rows = db().execute("SELECT * FROM scans WHERE user_id=? ORDER BY id DESC",
                        (session["user_id"],)).fetchall()
    counts = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    return render_template("history.html", rows=rows, info=config.CLASS_INFO, counts=counts)


@app.route("/history/<int:scan_id>/delete", methods=["POST"])
@login_required
def delete_scan(scan_id):
    row = db().execute("SELECT * FROM scans WHERE id=? AND user_id=?", (scan_id, session["user_id"])).fetchone()
    if row:
        for fn in (row["image_file"], row["gradcam_file"]):
            p = safe_join(str(UPLOAD_DIR), fn)
            if p and os.path.isfile(p):
                os.remove(p)
        db().execute("DELETE FROM scans WHERE id=?", (scan_id,))
        db().commit()
    return redirect(url_for("history"))


@app.route("/model")
@login_required
def model_info():
    run = Path(config.MODEL_DIR)
    metrics = None
    arch = "No configured run"
    if (run / "run.json").exists():
        arch = json.loads((run / "run.json").read_text())["arch"]
        if (run / "test/metrics.json").exists():
            metrics = json.loads((run / "test/metrics.json").read_text())
            from data import digest
            if metrics.get("checkpoint_sha256") != digest(Path(config.MODEL_PATH).read_bytes()):
                abort(503)
    return render_template("model.html", metrics=metrics, arch=arch, info=config.CLASS_INFO)


@app.route("/reports/<fn>")
@login_required
def report_file(fn):
    if fn == "accuracy_loss.png":
        return send_from_directory(config.MODEL_DIR, fn)
    if fn != "confusion_matrix.png":
        abort(404)
    return send_from_directory(config.REPORTS_DIR, fn)


@app.route("/uploads/<fn>")
@login_required
def uploaded(fn):
    if not db().execute("SELECT 1 FROM scans WHERE user_id=? AND (image_file=? OR gradcam_file=?)",
                        (session["user_id"], fn, fn)).fetchone():
        abort(404)
    return send_from_directory(UPLOAD_DIR, fn)


@app.get("/api/csrf")
def token():
    return jsonify(csrf=session.setdefault("csrf", secrets.token_hex(32)))


@app.post("/api/predict")
def api_predict():
    r = run_prediction()
    return jsonify(label=r["label"], confidence=r["confidence"], probabilities=r["probabilities"],
                   looks_like_mri=r["looks_like_mri"], research_only=True,
                   heatmap_png_base64=base64.b64encode(png(r["heatmap"])).decode(),
                   gradcam_png_base64=base64.b64encode(png(r["gradcam"])).decode())


@app.get("/health")
def health():
    try:
        with lock:
            get_model()
    except Exception:
        return jsonify(status="unavailable"), 503
    return jsonify(status="ready")


init_db()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
