"""
app.py

Flask backend for the AI Cheating Detection exam system.

Roles:
  - Student:   registers with a @ggi.ac.in email, logs in, picks an active
               test, and takes it under FaceMonitor + ObjectMonitor +
               voice detection + tab/window/fullscreen guarding. Can look
               up every past attempt under "My Results".
  - Examiner:  creates and manages their OWN tests (questions, duration,
               shuffle, attempts, safe alert score), reviews flagged
               sessions and decides whether to release each result.
  - Admin:     manages student accounts, examiner accounts (any number),
               and can switch any test on/off.

Alert score
-----------
Every proctoring event adds weighted points to the attempt's alert score
(see VIOLATION_WEIGHTS). A sustained condition (e.g. looking away for a
minute) only scores once per ALERT_COOLDOWN_SECONDS, so honest students
aren't punished for a single long glance. Each test has a "safe alert
score". When the score reaches it, the attempt is terminated automatically
and marked "terminated". Below it, the examiner reviews the attempt and
chooses to release the result or mark it invalid.

Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import re
import json
import uuid
import csv
import time
import random
import threading
from datetime import datetime

import cv2
import numpy as np
import base64
from flask import (Flask, render_template, request, redirect,
                    url_for, session, jsonify, flash)

from face_monitor import FaceMonitor
from object_monitor import ObjectMonitor
from session_logger import SessionLogger

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-fallback-change-me")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
DATA_DIR = os.path.join(BASE_DIR, "data")

STUDENTS_FILE = os.path.join(DATA_DIR, "students.json")
EXAMINERS_FILE = os.path.join(DATA_DIR, "examiners.json")
SESSIONS_FILE = os.path.join(DATA_DIR, "sessions.json")
TESTS_FILE = os.path.join(DATA_DIR, "tests.json")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

ALLOWED_EMAIL_DOMAIN = "@ggi.ac.in"

# ---------------- Alert-score tuning ----------------
# Points added to the alert score per counted event.
VIOLATION_WEIGHTS = {
    "face": 1,         # no face for a while / looking away
    "multi_face": 2,   # a second person in frame
    "object": 2,       # phone / book
    "voice": 1,        # talking
    "tab": 3,          # left the exam tab / window / fullscreen
}
ALERT_COOLDOWN_SECONDS = 10   # a continuing face/object condition scores once per this many seconds
TAB_DEDUPE_SECONDS = 3        # tab-hidden + window-blur + fullscreen-exit often fire together
VOICE_COOLDOWN_SECONDS = 5
ANSWER_GRACE_SECONDS = 30     # accept answers this long after the timer for network lag
DEFAULT_ALERT_THRESHOLD = 15

TAB_REASONS = {
    "tab_hidden": "Switched to another tab or minimised the browser",
    "window_blur": "Switched to another window or application",
    "fullscreen_exit": "Left fullscreen mode",
}

STATUS_PENDING = "pending"        # waiting for the examiner
STATUS_RELEASED = "released"      # examiner released the result
STATUS_INVALID = "invalid"        # examiner declared the attempt invalid
STATUS_TERMINATED = "terminated"  # auto-terminated: alert score hit the safe limit

# In-memory state for exam attempts that are currently in progress.
active_sessions = {}
_data_lock = threading.RLock()


# ---------------- JSON "database" helpers ----------------

def load_json(path, default):
    if not os.path.isfile(path):
        return default
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    with _data_lock:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def get_students():
    return load_json(STUDENTS_FILE, [])


def save_students(data):
    save_json(STUDENTS_FILE, data)


def get_examiners():
    return load_json(EXAMINERS_FILE, [])


def save_examiners(data):
    save_json(EXAMINERS_FILE, data)


def normalize_session(s):
    """Fill in fields that older records (from before alert scores /
    statuses existed) don't have, so every template can rely on them."""
    status = s.get("status") or (STATUS_RELEASED if s.get("released") else STATUS_PENDING)
    s["status"] = status
    s["released"] = (status == STATUS_RELEASED)
    s["alert_score"] = s.get("alert_score", s.get("violations", 0))
    s["violations"] = s["alert_score"]          # legacy name still used by some templates
    s.setdefault("alert_threshold", 0)
    s.setdefault("termination_reason", "")
    s.setdefault("test_id", "")
    s.setdefault("student_email", "")
    return s


def get_sessions():
    return [normalize_session(s) for s in load_json(SESSIONS_FILE, [])]


def save_sessions(data):
    save_json(SESSIONS_FILE, data)


def normalize_test(t):
    """Older tests.json entries only have id/title/active/questions. The
    defaults here keep them behaving exactly as before (15 minutes,
    unlimited attempts, fixed order)."""
    t.setdefault("description", "")
    t.setdefault("created_by", "")
    t.setdefault("active", False)
    t.setdefault("duration_minutes", 15)
    t.setdefault("shuffle", False)
    t.setdefault("max_attempts", 0)                       # 0 = unlimited
    t.setdefault("alert_threshold", DEFAULT_ALERT_THRESHOLD)  # 0 = never auto-terminate
    return t


def get_tests():
    return [normalize_test(t) for t in load_json(TESTS_FILE, [])]


def get_test(test_id):
    return next((t for t in get_tests() if t["id"] == test_id), None)


def save_tests(data):
    save_json(TESTS_FILE, data)


def seed_default_tests():
    """Create a couple of sample tests on first run, one active, one not."""
    if os.path.isfile(TESTS_FILE):
        return
    default_tests = [
        {
            "id": "t1",
            "title": "Data Structures Final Quiz",
            "created_by": "examiner1",
            "active": True,
            "questions": [
                {"id": 1, "text": "Which library is used in this project to detect facial landmarks in real time?",
                 "options": ["TensorFlow", "MediaPipe", "PyTorch", "Scikit-learn"], "answer": "MediaPipe"},
                {"id": 2, "text": "What does the OpenCV function solvePnP() estimate?",
                 "options": ["Image brightness", "3D head pose/rotation from 2D points",
                             "Number of faces in frame", "Audio volume"],
                 "answer": "3D head pose/rotation from 2D points"},
                {"id": 3, "text": "In head pose estimation, which angle describes a left-right head turn?",
                 "options": ["Roll", "Pitch", "Yaw", "Tilt"], "answer": "Yaw"},
                {"id": 4, "text": "Why does the system wait before raising a 'no face' alert instead of alerting instantly?",
                 "options": ["To save battery", "To avoid false alarms from brief, natural movement",
                             "Because MediaPipe is slow", "It doesn't wait, it alerts instantly"],
                 "answer": "To avoid false alarms from brief, natural movement"},
                {"id": 5, "text": "What format is used to log detected violations for later review?",
                 "options": ["PDF", "CSV", "XML", "Plain image"], "answer": "CSV"},
            ],
        },
        {
            "id": "t2",
            "title": "Operating Systems Midterm",
            "created_by": "examiner1",
            "active": False,
            "questions": [
                {"id": 1, "text": "What is a deadlock?",
                 "options": ["A crashed process", "Two or more processes waiting on each other forever",
                             "A memory leak", "A type of scheduler"],
                 "answer": "Two or more processes waiting on each other forever"},
                {"id": 2, "text": "Which scheduling algorithm can cause starvation?",
                 "options": ["Round Robin", "FCFS", "Priority Scheduling", "None of these"],
                 "answer": "Priority Scheduling"},
            ],
        },
    ]
    save_tests([normalize_test(t) for t in default_tests])


seed_default_tests()


def seed_default_examiner():
    """On a fresh deploy (no data/examiners.json), create the default
    examiner so the examiner portal is usable. The admin can add more and
    should change this password. Admin account is configured in code above."""
    if os.path.isfile(EXAMINERS_FILE):
        return
    save_examiners([{"name": "Default Examiner", "username": "examiner1",
                     "password": os.environ.get("DEFAULT_EXAMINER_PASSWORD", "examiner123")}])


seed_default_examiner()


def decode_frame(data_url):
    header, encoded = data_url.split(",", 1)
    binary = base64.b64decode(encoded)
    arr = np.frombuffer(binary, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def read_violation_log(log_path):
    rows = []
    if log_path and os.path.isfile(log_path):
        with open(log_path, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    return rows


def is_valid_college_email(email):
    return email.lower().strip().endswith(ALLOWED_EMAIL_DOMAIN)


# ---------------- Ownership helpers (multi-examiner) ----------------
# A test belongs to the examiner who created it. If that examiner has been
# removed by the admin (or the test predates ownership), the test is
# "shared": any examiner can manage it, and doing so adopts it.

def examiner_usernames():
    return {e["username"].lower() for e in get_examiners()}


def _owned_by(owner, username):
    owner = (owner or "").lower()
    return owner == username.lower() or owner not in examiner_usernames()


def can_manage_test(test, username):
    return _owned_by(test.get("created_by", ""), username)


def session_owner(s):
    if s.get("test_owner") is not None:
        return s["test_owner"]
    t = get_test(s.get("test_id"))
    return t.get("created_by", "") if t else ""


def can_review_session(s, username):
    return _owned_by(session_owner(s), username)


# ---------------- Attempt lifecycle ----------------

def seconds_left(entry):
    return entry["started_at"] + entry["duration_seconds"] - time.time()


def get_active_attempt(email):
    for sid, entry in list(active_sessions.items()):
        if entry.get("student_email") == email:
            return sid, entry
    return None, None


def current_entry():
    """The in-progress attempt belonging to the logged-in student, or None."""
    sid = session.get("session_id")
    entry = active_sessions.get(sid) if sid else None
    if entry and entry.get("student_email") == session.get("student_email"):
        return sid, entry
    return None, None


def safe_filename_part(text):
    return re.sub(r"[^A-Za-z0-9_-]", "_", text or "student")[:40]


def start_attempt(test):
    """Create the in-memory state (monitors, logger, answer key) for a new attempt."""
    session_id = str(uuid.uuid4())
    roll = session.get("roll")
    log_path = os.path.join(LOG_DIR, f"{safe_filename_part(roll)}_{session_id[:8]}.csv")
    shared_logger = SessionLogger(log_path)

    # The browser never receives the "answer" field, so it can't be read from page source.
    public_questions = [{"id": q["id"], "text": q["text"], "options": list(q["options"])}
                        for q in test["questions"]]
    if test.get("shuffle"):
        random.shuffle(public_questions)
        for q in public_questions:
            random.shuffle(q["options"])

    entry = {
        "face_monitor": FaceMonitor(logger=shared_logger),
        "object_monitor": ObjectMonitor(logger=shared_logger),
        "logger": shared_logger,
        "student_email": session.get("student_email"),
        "name": session.get("name"),
        "roll": roll,
        "log_path": log_path,
        "test_id": test["id"],
        "test_title": test["title"],
        "test_owner": test.get("created_by", ""),
        "answer_key": {str(q["id"]): q["answer"] for q in test["questions"]},
        "public_questions": public_questions,
        "answers": {},
        "total": len(test["questions"]),
        "alert_score": 0,
        "incidents": 0,
        "alert_threshold": int(test["alert_threshold"]),
        "last_flag": {},
        "started_at": time.time(),
        "duration_seconds": int(test["duration_minutes"]) * 60,
    }
    active_sessions[session_id] = entry
    return session_id, entry


def finalize_attempt(session_id, terminated=False, reason=""):
    """Score the attempt, save it to sessions.json and tear down the monitors.
    Safe to call twice: only the first caller gets the record."""
    with _data_lock:
        entry = active_sessions.pop(session_id, None)
        if entry is None:
            return None

        answers = entry["answers"]
        score = sum(1 for qid, correct in entry["answer_key"].items() if answers.get(qid) == correct)

        try:
            entry["face_monitor"].release()
        except Exception:
            pass

        if terminated:
            entry["logger"].log("system", f"alert_score={entry['alert_score']}", f"TERMINATED: {reason}")

        record = {
            "id": session_id,
            "student_email": entry["student_email"],
            "name": entry["name"],
            "roll": entry["roll"],
            "test_id": entry["test_id"],
            "test_title": entry["test_title"],
            "test_owner": entry["test_owner"],
            "score": score,
            "total": entry["total"],
            "alert_score": entry["alert_score"],
            "alert_threshold": entry["alert_threshold"],
            "incidents": entry["incidents"],
            "log_file": entry["log_path"],
            "started_at": datetime.fromtimestamp(entry["started_at"]).isoformat(timespec="seconds"),
            "submitted_at": datetime.now().isoformat(timespec="seconds"),
            "status": STATUS_TERMINATED if terminated else STATUS_PENDING,
            "termination_reason": reason if terminated else "",
            "released": False,
        }
        all_sessions = load_json(SESSIONS_FILE, [])
        all_sessions.append(record)
        save_json(SESSIONS_FILE, all_sessions)
        return record


def sweep_expired(email):
    """If a student walked away from an attempt and the time is long gone,
    record it now so it shows up in results and for the examiner."""
    sid, entry = get_active_attempt(email)
    if entry and seconds_left(entry) < -ANSWER_GRACE_SECONDS:
        finalize_attempt(sid)
        if session.get("session_id") == sid:
            session.pop("session_id", None)


def attempts_used(email, roll, test_id):
    return sum(1 for s in student_sessions(email, roll) if s.get("test_id") == test_id)


def student_sessions(email, roll):
    out = []
    for s in get_sessions():
        if s["student_email"]:
            if s["student_email"] == email:
                out.append(s)
        elif s.get("roll") == roll:      # legacy records saved before emails were stored
            out.append(s)
    return out


def register_violation(entry, category, weight, cooldown):
    """Add `weight` to the alert score unless this category already scored
    within `cooldown` seconds. Returns True if points were added."""
    now = time.time()
    if now - entry["last_flag"].get(category, 0) < cooldown:
        return False
    entry["last_flag"][category] = now
    entry["alert_score"] += weight
    entry["incidents"] += 1
    return True


def violation_payload(session_id, entry, **extra):
    """Common JSON reply for anything that can change the alert score.
    Terminates the attempt if the safe alert score has been reached."""
    threshold = entry["alert_threshold"]
    payload = {
        "alert_score": entry["alert_score"],
        "alert_threshold": threshold,
        "violation_count": entry["alert_score"],
        "terminated": False,
    }
    payload.update(extra)

    if threshold > 0 and entry["alert_score"] >= threshold:
        reason = f"Alert score {entry['alert_score']} reached the safe limit of {threshold}."
        if finalize_attempt(session_id, terminated=True, reason=reason):
            session.pop("session_id", None)
        payload["terminated"] = True
        payload["redirect"] = url_for("exam_terminated")
    return payload


def face_category(status):
    if "Multiple" in status:
        return "multi_face", VIOLATION_WEIGHTS["multi_face"]
    if "No face" in status:
        return "no_face", VIOLATION_WEIGHTS["face"]
    return "looking_away", VIOLATION_WEIGHTS["face"]


# ==========================================================
# STUDENT ROUTES
# ==========================================================

def student_required():
    return "student_email" in session


@app.route("/")
def index():
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        roll = request.form.get("roll", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not all([name, roll, email, password, confirm]):
            error = "All fields are required."
        elif not is_valid_college_email(email):
            error = f"Please register with your college email ending in {ALLOWED_EMAIL_DOMAIN}"
        elif password != confirm:
            error = "Passwords do not match."
        else:
            students = get_students()
            if any(s["email"] == email for s in students):
                error = "An account with this email already exists."
            else:
                students.append({"name": name, "roll": roll, "email": email, "password": password})
                save_students(students)
                return redirect(url_for("login", registered="1"))

    return render_template("register.html", error=error, allowed_domain=ALLOWED_EMAIL_DOMAIN)


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        students = get_students()
        match = next((s for s in students if s["email"] == email and s["password"] == password), None)
        if not match:
            return render_template("login.html", error="Invalid email or password.", registered=None)

        session["student_email"] = match["email"]
        session["name"] = match["name"]
        session["roll"] = match["roll"]
        return redirect(url_for("tests_list"))

    registered = request.args.get("registered")
    return render_template("login.html", error=None, registered=registered)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/tests")
def tests_list():
    if not student_required():
        return redirect(url_for("login"))
    email, roll = session["student_email"], session.get("roll")
    sweep_expired(email)
    _, in_progress = get_active_attempt(email)

    cards = []
    for t in get_tests():
        resuming = bool(in_progress and in_progress["test_id"] == t["id"])
        if not t.get("active") and not resuming:
            continue
        used = attempts_used(email, roll, t["id"])
        limit = t["max_attempts"]
        cards.append({
            "test": t,
            "used": used,
            "limit": limit,
            "resuming": resuming,
            "can_start": resuming or limit == 0 or used < limit,
        })
    return render_template("tests.html", cards=cards, name=session.get("name"))


@app.route("/instructions/<test_id>")
def instructions(test_id):
    if not student_required():
        return redirect(url_for("login"))
    test = get_test(test_id)
    if not test or not test.get("active"):
        return redirect(url_for("tests_list"))
    email, roll = session["student_email"], session.get("roll")
    limit = test["max_attempts"]
    if limit and attempts_used(email, roll, test_id) >= limit:
        flash("You have used all your attempts for that test.")
        return redirect(url_for("tests_list"))
    return render_template("instructions.html", name=session.get("name"), test=test)


@app.route("/exam/<test_id>")
def exam(test_id):
    if not student_required():
        return redirect(url_for("login"))
    test = get_test(test_id)
    if not test:
        return redirect(url_for("tests_list"))

    email, roll = session["student_email"], session.get("roll")
    sid, entry = get_active_attempt(email)

    if entry and entry["test_id"] == test_id:
        # Refreshing (or reopening) the page resumes the same attempt with the
        # same clock -- it must not hand out a fresh timer.
        if seconds_left(entry) <= 0:
            finalize_attempt(sid)
            session.pop("session_id", None)
            flash("Your time for that exam ran out, so it was submitted automatically.")
            return redirect(url_for("my_results"))
        session["session_id"] = sid
    else:
        if entry:
            finalize_attempt(sid)        # abandoned attempt at a different test
            session.pop("session_id", None)
        if not test.get("active"):
            return redirect(url_for("tests_list"))
        limit = test["max_attempts"]
        if limit and attempts_used(email, roll, test_id) >= limit:
            flash("You have used all your attempts for that test.")
            return redirect(url_for("tests_list"))
        sid, entry = start_attempt(test)
        session["session_id"] = sid

    return render_template(
        "exam.html",
        questions=entry["public_questions"],
        saved_answers=entry["answers"],
        name=session.get("name"),
        test_title=entry["test_title"],
        remaining_seconds=max(0, int(seconds_left(entry))),
        alert_score=entry["alert_score"],
        alert_threshold=entry["alert_threshold"],
    )


@app.route("/api/monitor", methods=["POST"])
def api_monitor():
    sid, entry = current_entry()
    if not entry:
        return jsonify({"error": "No active session"}), 401

    data = request.get_json(silent=True) or {}
    image_data_url = data.get("image")
    if not image_data_url:
        return jsonify({"error": "No image received"}), 400

    try:
        frame = decode_frame(image_data_url)
    except Exception as e:
        return jsonify({"error": f"Could not decode frame: {e}"}), 400

    face_status, frame = entry["face_monitor"].analyze_frame(frame)
    object_status, frame = entry["object_monitor"].analyze_frame(frame)

    face_alert = face_status.startswith("ALERT")
    object_alert = object_status.startswith("ALERT")

    if face_alert:
        category, weight = face_category(face_status)
        register_violation(entry, category, weight, ALERT_COOLDOWN_SECONDS)
    if object_alert:
        register_violation(entry, "object", VIOLATION_WEIGHTS["object"], ALERT_COOLDOWN_SECONDS)

    is_alert = face_alert or object_alert
    alert_text = face_status if face_alert else (object_status if object_alert else "OK")

    return jsonify(violation_payload(
        sid, entry,
        face_status=face_status,
        object_status=object_status,
        status=alert_text,
        is_alert=is_alert,
    ))


@app.route("/api/voice-alert", methods=["POST"])
def api_voice_alert():
    sid, entry = current_entry()
    if not entry:
        return jsonify({"error": "No active session"}), 401

    data = request.get_json(silent=True) or {}
    try:
        level = float(data.get("level", 0))
    except (TypeError, ValueError):
        level = 0.0

    status = f"ALERT: Voice detected (level {level:.0f})"
    if register_violation(entry, "voice", VIOLATION_WEIGHTS["voice"], VOICE_COOLDOWN_SECONDS):
        entry["logger"].log("voice", f"level={level:.1f}", status)

    return jsonify(violation_payload(sid, entry, status=status, is_alert=True))


@app.route("/api/tab-violation", methods=["POST"])
def api_tab_violation():
    """Called by the exam page when the student leaves the exam tab/window
    or exits fullscreen. Browsers can't physically stop that, so it is
    detected, recorded and scored instead."""
    sid, entry = current_entry()
    if not entry:
        return jsonify({"error": "No active session"}), 401

    data = request.get_json(silent=True) or {}
    reason = data.get("reason")
    if reason not in TAB_REASONS:
        return jsonify({"error": "Unknown reason"}), 400

    label = TAB_REASONS[reason]
    status = f"ALERT: {label}"
    if register_violation(entry, "tab", VIOLATION_WEIGHTS["tab"], TAB_DEDUPE_SECONDS):
        entry["logger"].log("tab", reason, status)

    return jsonify(violation_payload(sid, entry, status=status, is_alert=True))


@app.route("/api/answer", methods=["POST"])
def api_answer():
    sid, entry = current_entry()
    if not entry:
        return jsonify({"error": "No active session"}), 401
    if seconds_left(entry) < -ANSWER_GRACE_SECONDS:
        return jsonify({"error": "Time is over"}), 403

    data = request.get_json(silent=True) or {}
    qid = str(data.get("question_id"))
    if qid not in entry["answer_key"]:
        return jsonify({"error": "Unknown question"}), 400
    entry["answers"][qid] = data.get("answer")
    return jsonify({"ok": True})


@app.route("/submit", methods=["POST"])
def submit():
    if not student_required():
        return redirect(url_for("login"))
    sid, entry = current_entry()
    if not entry:
        return redirect(url_for("my_results"))

    record = finalize_attempt(sid)
    session.pop("session_id", None)
    if not record:
        return redirect(url_for("my_results"))
    return render_template("submitted.html", record=record)


@app.route("/exam-terminated")
def exam_terminated():
    if not student_required():
        return redirect(url_for("login"))
    return render_template("exam_terminated.html", name=session.get("name"))


@app.route("/results")
def my_results():
    """Every past attempt of the logged-in student, with results for those
    the examiner has released."""
    if not student_required():
        return redirect(url_for("login"))
    email, roll = session["student_email"], session.get("roll")
    sweep_expired(email)

    rows = sorted(student_sessions(email, roll), key=lambda s: s["submitted_at"], reverse=True)
    for r in rows:
        r["percent"] = round(100 * r["score"] / r["total"]) if r.get("total") else 0
    return render_template("results.html", results=rows, name=session.get("name"))


@app.route("/check-result", methods=["GET", "POST"])
def check_result():
    # Old public roll-number lookup. Results now live behind the student's
    # login (anyone could look up anyone's result by roll number before).
    return redirect(url_for("my_results"))


# ==========================================================
# EXAMINER ROUTES
# ==========================================================

def examiner_required():
    return session.get("examiner_user") is not None


@app.route("/examiner/login", methods=["GET", "POST"])
def examiner_login():
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        match = next((e for e in get_examiners()
                      if e["username"].lower() == username and e["password"] == password), None)
        if match:
            session["examiner_user"] = match["username"]
            session["examiner_name"] = match.get("name", match["username"])
            return redirect(url_for("examiner_dashboard"))
        return render_template("examiner_login.html", error="Invalid examiner credentials.")
    return render_template("examiner_login.html", error=None)


@app.route("/examiner/logout")
def examiner_logout():
    session.pop("examiner_user", None)
    session.pop("examiner_name", None)
    return redirect(url_for("examiner_login"))


@app.route("/examiner/dashboard")
def examiner_dashboard():
    if not examiner_required():
        return redirect(url_for("examiner_login"))
    uname = session["examiner_user"]
    mine = [s for s in get_sessions() if can_review_session(s, uname)]
    mine.sort(key=lambda s: s["submitted_at"], reverse=True)
    needs_review = sum(1 for s in mine if s["status"] in (STATUS_PENDING, STATUS_TERMINATED))
    return render_template("examiner_dashboard.html", sessions=mine, needs_review=needs_review,
                            examiner_name=session.get("examiner_name"))


@app.route("/examiner/session/<session_id>")
def examiner_session_detail(session_id):
    if not examiner_required():
        return redirect(url_for("examiner_login"))
    target = next((s for s in get_sessions() if s["id"] == session_id), None)
    if not target or not can_review_session(target, session["examiner_user"]):
        return redirect(url_for("examiner_dashboard"))
    log_rows = read_violation_log(target.get("log_file", ""))
    return render_template("examiner_detail.html", s=target, log_rows=log_rows,
                            examiner_name=session.get("examiner_name"))


@app.route("/examiner/session/<session_id>/decision", methods=["POST"])
def examiner_decide(session_id):
    """The examiner's call on an attempt: release the result, mark it
    invalid (withheld), or put it back to pending."""
    if not examiner_required():
        return redirect(url_for("examiner_login"))
    decision = request.form.get("decision")
    new_status = {"release": STATUS_RELEASED, "invalid": STATUS_INVALID,
                  "pending": STATUS_PENDING}.get(decision)
    if new_status:
        with _data_lock:
            all_sessions = load_json(SESSIONS_FILE, [])
            for s in all_sessions:
                if s["id"] == session_id and can_review_session(normalize_session(dict(s)), session["examiner_user"]):
                    s["status"] = new_status
                    s["released"] = (new_status == STATUS_RELEASED)
                    s["reviewed_by"] = session["examiner_user"]
            save_sessions(all_sessions)
    return redirect(url_for("examiner_session_detail", session_id=session_id))


# ---------- Examiner: create / edit tests ----------

def _int_field(form, name, label, lo, hi):
    raw = (form.get(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{label} must be a whole number.")
    if not lo <= value <= hi:
        raise ValueError(f"{label} must be between {lo} and {hi}.")
    return value


def parse_test_form(form):
    """Validate the test form. Returns (fields, questions, builder_questions, error).
    builder_questions is what to hand back to the form if something is wrong."""
    raw = form.get("questions_json", "[]")
    try:
        data = json.loads(raw)
        if not isinstance(data, list):
            data = []
    except ValueError:
        data = []

    try:
        title = form.get("title", "").strip()
        if not title:
            raise ValueError("Give the test a title.")
        if len(title) > 120:
            raise ValueError("The title is too long (max 120 characters).")
        fields = {
            "title": title,
            "description": form.get("description", "").strip()[:1000],
            "duration_minutes": _int_field(form, "duration_minutes", "Duration (minutes)", 1, 300),
            "alert_threshold": _int_field(form, "alert_threshold", "Safe alert score", 0, 500),
            "max_attempts": _int_field(form, "max_attempts", "Attempts allowed", 0, 10),
            "shuffle": bool(form.get("shuffle")),
            "active": bool(form.get("active")),
        }

        if not data:
            raise ValueError("Add at least one question.")
        if len(data) > 200:
            raise ValueError("A test can have at most 200 questions.")

        questions = []
        for i, q in enumerate(data, start=1):
            if not isinstance(q, dict):
                raise ValueError(f"Question {i} is malformed.")
            text = str(q.get("text", "")).strip()
            if not text:
                raise ValueError(f"Question {i} has no text.")
            if len(text) > 1000:
                raise ValueError(f"Question {i} is too long (max 1000 characters).")

            opts_raw = [str(o).strip() for o in q.get("options", [])]
            try:
                correct_idx = int(q.get("correct"))
            except (TypeError, ValueError):
                raise ValueError(f"Question {i}: pick the correct answer.")
            if not 0 <= correct_idx < len(opts_raw) or not opts_raw[correct_idx]:
                raise ValueError(f"Question {i}: the correct answer must be one of the filled-in options.")

            options = [o for o in opts_raw if o]
            if len(options) < 2:
                raise ValueError(f"Question {i} needs at least 2 options.")
            if len(options) > 8:
                raise ValueError(f"Question {i} has too many options (max 8).")
            if any(len(o) > 300 for o in options):
                raise ValueError(f"Question {i} has an option that is too long (max 300 characters).")
            if len({o.lower() for o in options}) != len(options):
                raise ValueError(f"Question {i} has two identical options.")

            questions.append({"id": i, "text": text, "options": options, "answer": opts_raw[correct_idx]})
        return fields, questions, data, None
    except ValueError as e:
        return None, None, data, str(e)


def test_to_builder(test):
    return [{"text": q["text"], "options": q["options"],
             "correct": q["options"].index(q["answer"]) if q["answer"] in q["options"] else 0}
            for q in test["questions"]]


@app.route("/examiner/tests")
def examiner_tests():
    if not examiner_required():
        return redirect(url_for("examiner_login"))
    uname = session["examiner_user"]
    all_sessions = get_sessions()
    rows = []
    for t in get_tests():
        if not can_manage_test(t, uname):
            continue
        attempts = [s for s in all_sessions if s["test_id"] == t["id"]]
        rows.append({
            "test": t,
            "attempts": len(attempts),
            "to_review": sum(1 for s in attempts if s["status"] in (STATUS_PENDING, STATUS_TERMINATED)),
            "shared": (t.get("created_by", "").lower() != uname.lower()),
        })
    return render_template("examiner_tests.html", rows=rows, examiner_name=session.get("examiner_name"))


def _render_test_form(mode, test, form, builder_questions, error):
    return render_template("examiner_test_form.html", mode=mode, test=test, form=form,
                            builder_questions=builder_questions, error=error,
                            weights=VIOLATION_WEIGHTS, cooldown=ALERT_COOLDOWN_SECONDS,
                            examiner_name=session.get("examiner_name"))


@app.route("/examiner/tests/new", methods=["GET", "POST"])
def examiner_test_new():
    if not examiner_required():
        return redirect(url_for("examiner_login"))

    if request.method == "POST":
        fields, questions, builder, error = parse_test_form(request.form)
        if error:
            return _render_test_form("new", None, request.form, builder, error)
        tests = get_tests()
        test = dict(fields, id="t" + uuid.uuid4().hex[:8],
                    created_by=session["examiner_user"], questions=questions)
        tests.append(test)
        save_tests(tests)
        flash(f"Test “{test['title']}” created" + (" and published to students." if test["active"] else " as a draft. Publish it when you're ready."))
        return redirect(url_for("examiner_tests"))

    defaults = {"title": "", "description": "", "duration_minutes": 30,
                "alert_threshold": DEFAULT_ALERT_THRESHOLD, "max_attempts": 1,
                "shuffle": "", "active": ""}
    return _render_test_form("new", None, defaults, [], None)


@app.route("/examiner/tests/<test_id>/edit", methods=["GET", "POST"])
def examiner_test_edit(test_id):
    if not examiner_required():
        return redirect(url_for("examiner_login"))
    uname = session["examiner_user"]
    tests = get_tests()
    test = next((t for t in tests if t["id"] == test_id), None)
    if not test or not can_manage_test(test, uname):
        return redirect(url_for("examiner_tests"))

    if request.method == "POST":
        fields, questions, builder, error = parse_test_form(request.form)
        if error:
            return _render_test_form("edit", test, request.form, builder, error)
        test.update(fields)
        test["questions"] = questions
        test["created_by"] = test.get("created_by") if test.get("created_by", "").lower() == uname.lower() else uname
        save_tests(tests)
        flash(f"Test “{test['title']}” saved.")
        return redirect(url_for("examiner_tests"))

    form = {
        "title": test["title"], "description": test["description"],
        "duration_minutes": test["duration_minutes"], "alert_threshold": test["alert_threshold"],
        "max_attempts": test["max_attempts"],
        "shuffle": "on" if test["shuffle"] else "", "active": "on" if test["active"] else "",
    }
    attempts = sum(1 for s in get_sessions() if s["test_id"] == test_id)
    return _render_test_form("edit", dict(test, attempts=attempts), form, test_to_builder(test), None)


@app.route("/examiner/tests/<test_id>/toggle", methods=["POST"])
def examiner_test_toggle(test_id):
    if not examiner_required():
        return redirect(url_for("examiner_login"))
    tests = get_tests()
    for t in tests:
        if t["id"] == test_id and can_manage_test(t, session["examiner_user"]):
            t["active"] = not t["active"]
    save_tests(tests)
    return redirect(url_for("examiner_tests"))


@app.route("/examiner/tests/<test_id>/delete", methods=["POST"])
def examiner_test_delete(test_id):
    if not examiner_required():
        return redirect(url_for("examiner_login"))
    tests = get_tests()
    keep = [t for t in tests if not (t["id"] == test_id and can_manage_test(t, session["examiner_user"]))]
    if len(keep) != len(tests):
        save_tests(keep)
        flash("Test deleted. Past attempts and their results are kept.")
    return redirect(url_for("examiner_tests"))


# ==========================================================
# ADMIN ROUTES
# ==========================================================

def admin_required():
    return session.get("admin_user") is not None


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["admin_user"] = username
            return redirect(url_for("admin_dashboard"))
        return render_template("admin_login.html", error="Invalid administrator credentials.")
    return render_template("admin_login.html", error=None)


@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_user", None)
    return redirect(url_for("admin_login"))


@app.route("/admin/dashboard")
def admin_dashboard():
    if not admin_required():
        return redirect(url_for("admin_login"))
    all_sessions = get_sessions()
    examiners = get_examiners()
    students = get_students()
    tests = get_tests()
    stats = {
        "total_students": len(students),
        "total_examiners": len(examiners),
        "total_attempts": len(all_sessions),
        "active_tests": sum(1 for t in tests if t.get("active")),
        "pending_review": sum(1 for s in all_sessions if s["status"] in (STATUS_PENDING, STATUS_TERMINATED)),
    }
    recent = sorted(all_sessions, key=lambda s: s["submitted_at"], reverse=True)[:8]
    return render_template("admin_dashboard.html", stats=stats, recent=recent)


@app.route("/admin/students")
def admin_students():
    """Read-only view of all exam ATTEMPTS (scores/flags), not accounts."""
    if not admin_required():
        return redirect(url_for("admin_login"))
    all_sessions = sorted(get_sessions(), key=lambda s: s["submitted_at"], reverse=True)
    return render_template("admin_students.html", sessions=all_sessions)


@app.route("/admin/manage-students", methods=["GET", "POST"])
def admin_manage_students():
    """Add or remove registered STUDENT ACCOUNTS."""
    if not admin_required():
        return redirect(url_for("admin_login"))

    error = None
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        roll = request.form.get("roll", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()
        students = get_students()
        if not all([name, roll, email, password]):
            error = "All fields are required."
        elif not is_valid_college_email(email):
            error = f"Student email must end in {ALLOWED_EMAIL_DOMAIN}"
        elif any(s["email"] == email for s in students):
            error = "A student with this email already exists."
        else:
            students.append({"name": name, "roll": roll, "email": email, "password": password})
            save_students(students)

    return render_template("admin_manage_students.html", students=get_students(),
                            error=error, allowed_domain=ALLOWED_EMAIL_DOMAIN)


@app.route("/admin/manage-students/delete/<email>", methods=["POST"])
def admin_delete_student(email):
    if not admin_required():
        return redirect(url_for("admin_login"))
    students = [s for s in get_students() if s["email"] != email]
    save_students(students)
    return redirect(url_for("admin_manage_students"))


@app.route("/admin/examiners", methods=["GET", "POST"])
def admin_examiners():
    """Add and remove examiner (teacher) accounts. Any number can exist."""
    if not admin_required():
        return redirect(url_for("admin_login"))

    error = None
    examiners = get_examiners()

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "").strip()
        if not name or not username or not password:
            error = "All fields are required."
        elif not re.fullmatch(r"[a-z0-9._-]{3,30}", username):
            error = "Username must be 3-30 characters: letters, numbers, dot, dash or underscore."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif any(e["username"].lower() == username for e in examiners):
            error = "That username is already taken."
        else:
            examiners.append({"name": name, "username": username, "password": password})
            save_examiners(examiners)
            examiners = get_examiners()

    tests = get_tests()
    counts = {e["username"]: sum(1 for t in tests if t.get("created_by", "").lower() == e["username"].lower())
              for e in examiners}
    return render_template("admin_examiners.html", examiners=examiners, counts=counts, error=error)


@app.route("/admin/examiners/delete/<username>", methods=["POST"])
def admin_delete_examiner(username):
    if not admin_required():
        return redirect(url_for("admin_login"))
    examiners = [e for e in get_examiners() if e["username"] != username]
    save_examiners(examiners)
    return redirect(url_for("admin_examiners"))


@app.route("/admin/tests", methods=["GET", "POST"])
def admin_tests():
    """Admin override: switch any test on or off. (Examiners create and edit
    their own tests from their portal.)"""
    if not admin_required():
        return redirect(url_for("admin_login"))

    tests = get_tests()
    if request.method == "POST":
        test_id = request.form.get("test_id")
        for t in tests:
            if t["id"] == test_id:
                t["active"] = not t.get("active", False)
        save_tests(tests)

    return render_template("admin_tests.html", tests=get_tests(),
                            examiner_names=examiner_usernames())


if __name__ == "__main__":
    # 0.0.0.0 + $PORT (Railway/Render/HF inject PORT); debug off for deployment.
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
