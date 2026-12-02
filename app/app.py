"""Flask web app: register/login, upload MRI, get ResNet50 prediction + Grad-CAM, view history.

Run from the project root:  python app/app.py   ->  http://127.0.0.1:5000
"""
import base64
import io
import os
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
from model_utils import load_class_names, predict  # noqa: E402

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
UPLOAD_DIR = os.path.join(ROOT, "app", "uploads")
DB_PATH = os.path.join(ROOT, "app", "brain_tumor.db")
ALLOWED = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------- model (loaded once) ----------
_model, _classes = None, None


def get_model():
    global _model, _classes
    if _model is None:
        if not os.path.exists(config.MODEL_PATH):
            raise RuntimeError("Model not found. Run `python train.py` first "
                               "(or put resnet50_brain_tumor.keras in the model/ folder).")
        import tensorflow as tf
        _model = tf.keras.models.load_model(config.MODEL_PATH)
        _classes = load_class_names()
    return _model, _classes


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
    with sqlite3.connect(DB_PATH) as c:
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
        if not name or "@" not in email or len(pw) < 6:
            flash("Enter a name, a valid email and a password of at least 6 characters.", "error")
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
            return redirect(request.args.get("next") or url_for("index"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- main pages ----------
def save_rgb(rgb, name):
    cv2.imwrite(os.path.join(UPLOAD_DIR, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def run_prediction(data):
    model, classes = get_model()
    r = predict(model, classes, data)
    stem = uuid.uuid4().hex[:12]
    img_file, cam_file = f"{stem}.png", f"{stem}_cam.png"
    save_rgb(r["image"], img_file)
    save_rgb(r["gradcam"], cam_file)
    r.update(image_file=img_file, gradcam_file=cam_file)
    return r


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    result = None
    if request.method == "POST":
        f = request.files.get("image")
        if not f or not f.filename:
            flash("Please choose an MRI image to upload.", "error")
        elif f.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
            flash("Unsupported file type. Upload a JPG, PNG, BMP or TIFF image.", "error")
        else:
            try:
                result = run_prediction(f.read())
                import json
                db().execute(
                    "INSERT INTO scans(user_id,patient_name,image_file,gradcam_file,label,confidence,"
                    "probabilities,created_at) VALUES(?,?,?,?,?,?,?,?)",
                    (session["user_id"], request.form.get("patient", "").strip() or "—",
                     result["image_file"], result["gradcam_file"], result["label"],
                     result["confidence"], json.dumps(result["probabilities"]),
                     datetime.now().strftime("%Y-%m-%d %H:%M")))
                db().commit()
            except ValueError:
                flash("That file could not be read as an image.", "error")
            except RuntimeError as e:
                flash(str(e), "error")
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
            p = os.path.join(UPLOAD_DIR, fn)
            if os.path.exists(p):
                os.remove(p)
        db().execute("DELETE FROM scans WHERE id=?", (scan_id,))
        db().commit()
    return redirect(url_for("history"))


@app.route("/model")
@login_required
def model_info():
    import json
    metrics_path = os.path.join(config.REPORTS_DIR, "metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else None
    return render_template("model.html", metrics=metrics, info=config.CLASS_INFO)


@app.route("/reports/<path:fn>")
@login_required
def report_file(fn):
    return send_from_directory(config.REPORTS_DIR, fn)


@app.route("/uploads/<path:fn>")
@login_required
def uploaded(fn):
    return send_from_directory(UPLOAD_DIR, fn)


# ---------- JSON API (for Postman / other clients) ----------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    f = request.files.get("image")
    if not f:
        return jsonify(error="send an image file in form field 'image'"), 400
    try:
        r = run_prediction(f.read())
    except ValueError:
        return jsonify(error="file is not a readable image"), 400
    except RuntimeError as e:
        return jsonify(error=str(e)), 503
    buf = cv2.imencode(".png", cv2.cvtColor(r["gradcam"], cv2.COLOR_RGB2BGR))[1]
    return jsonify(label=r["label"], display_name=config.CLASS_INFO.get(r["label"], (r["label"],))[0],
                   confidence=round(r["confidence"], 4),
                   probabilities={k: round(v, 4) for k, v in r["probabilities"].items()},
                   looks_like_mri=r["looks_like_mri"],
                   gradcam_png_base64=base64.b64encode(buf.tobytes()).decode())


@app.route("/health")
def health():
    return jsonify(status="ok", model_present=os.path.exists(config.MODEL_PATH))


init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
