# Proctor — AI-Powered Online Exam Proctoring System

A Flask web app for running online multiple-choice exams with real-time, AI-based cheating detection. The student's webcam and microphone are monitored during the exam, suspicious behaviour adds to an **alert score**, and examiners review each attempt before results are released.

**🔗 Live showcase:** [abhizenith.github.io/proctor](https://abhizenith.github.io/proctor/)

## Features

- **Face & gaze monitoring** (MediaPipe Face Landmarker + OpenCV `solvePnP`): detects no face, multiple faces, head turned away, and eyes looking off-screen.
- **Object detection** (YOLOv8n): flags phones and books in the frame.
- **Audio monitoring**: detects sustained talking through the microphone.
- **Browser lockdown measures**: required fullscreen, tab/window-switch detection, blocked right-click, copy/paste and dev-tool shortcuts.
- **Alert scoring with auto-termination**: each test has a configurable safe alert score; reaching it ends the exam automatically.
- **Three roles**: Admin, Examiner and Student, each with their own dashboard.
- **Session logs**: every proctoring event is written to a per-attempt CSV in `logs/`.

## Tech Stack

Python 3.10 · Flask · OpenCV · MediaPipe (Tasks API) · Ultralytics YOLOv8 · NumPy · HTML/CSS/JavaScript · Docker

## Quick Start

```bash
git clone https://github.com/AbhiZenith/proctor.git
cd proctor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

The face-landmark model (~3.7 MB) and YOLOv8n weights (~6 MB) download automatically on first use, so the first run needs an internet connection.

On Linux (including GitHub Codespaces), install these system libraries first:

```bash
sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0 libegl1 libgles2
```

### Default logins

| Role     | URL               | Username    | Password      |
|----------|-------------------|-------------|---------------|
| Admin    | `/admin/login`    | `admin`     | `admin123`    |
| Examiner | `/examiner/login` | `examiner1` | `examiner123` |

Students register themselves at `/register` (registration is limited to `@ggi.ac.in` email addresses).

> ⚠️ Change these credentials before any real use — see [Security notes](#security-notes).

## Roles

**Admin** adds and removes students and examiners, and can switch any test on or off.

**Examiner** creates tests under *My Tests* (questions, duration, question shuffling, attempts per student, safe alert score), and can publish, edit or delete them. Under *Sessions*, they review attempts on their own tests and mark each one **Valid — release result** or **Invalid — withhold result**.

**Student** sees published tests under *Tests* and every past attempt (plus released scores) under *My Results*.

## How the Alert Score Works

Each proctoring event adds points. Weights are set in `VIOLATION_WEIGHTS` at the top of `app.py`:

| Event                                 | Points |
|---------------------------------------|:------:|
| No face / looking away                | 1      |
| Second person in frame                | 2      |
| Phone or book detected                | 2      |
| Talking                               | 1      |
| Left tab / window / exited fullscreen | 3      |

A condition that continues (e.g. looking away for a minute) scores only once per `ALERT_COOLDOWN_SECONDS` (default 10 s), so a single lapse doesn't snowball.

When a student reaches the test's **safe alert score**, the exam ends automatically with status *terminated*. Below that threshold, the examiner makes the final call. Set the safe alert score to `0` to disable auto-termination.

## A Note on Tab Control

Browsers cannot physically stop a user from switching tabs. Instead, the exam page requires fullscreen, detects tab-hidden / window-blur / fullscreen-exit events (scored on the server), blocks right-click, copy/paste and shortcuts like F12 and Ctrl+U, and warns on reload or back navigation. For a true lockdown, pair it with [Safe Exam Browser](https://safeexambrowser.org/) or similar.

## Project Structure

```
exam_ui/
├── app.py               # Flask app: routes, scoring, session handling
├── face_monitor.py      # Face presence, head pose and eye-gaze detection
├── object_monitor.py    # YOLOv8 phone/book detection
├── session_logger.py    # Per-session CSV event logging
├── templates/           # Jinja2 pages for admin, examiner and student
├── static/css/          # Styles
├── data/                # JSON storage (tests, examiners, students, sessions)
├── logs/                # Session CSV logs (created at runtime)
├── requirements.txt
└── Dockerfile
```

## Deployment

Runs on any Docker host (Railway, Render, Hugging Face Spaces, etc.).

```bash
docker build -t proctor .
docker run -p 5000:5000 -e PORT=5000 -e SECRET_KEY=change-me proctor
```

**Environment variables**

| Variable                    | Required | Purpose                                        |
|-----------------------------|:--------:|------------------------------------------------|
| `SECRET_KEY`                | Yes      | Flask session signing key (use a long random string) |
| `PORT`                      | No       | Port to listen on (default `5000`; use `7860` on HF Spaces) |
| `DEFAULT_EXAMINER_PASSWORD` | No       | Password for the seeded default examiner       |

**Deployment notes**

- The Dockerfile pre-downloads the ML models at build time, falling back to download-on-first-use if the build has no internet.
- Camera and microphone access require **HTTPS** (all the hosts above provide it).
- Data is stored as JSON files on local disk. On hosts with ephemeral storage, registrations and results are lost on every redeploy or restart.
- Debug mode is off. If you see "Internal Server Error", check the host's runtime logs for the traceback.
- `requirements.txt` is unpinned and works with the latest MediaPipe (Tasks API).

## Behaviour Notes

- Refreshing the exam page resumes the same attempt with the same timer.
- Removing an examiner keeps their tests; they become "shared" and any examiner can adopt them.
- `/check-result` redirects to the logged-in student's *My Results* page.

## Security Notes

This project is suited to demos and small internal use. Before running it for real exams:

- Change `ADMIN_PASSWORD` in `app.py` and the default examiner password.
- Set a strong `SECRET_KEY`.
- Passwords are currently stored in plain text in the JSON files; consider hashing them (e.g. `werkzeug.security.generate_password_hash`).
- `.gitignore` excludes runtime data (`data/students.json`, `data/sessions.json`, `logs/*.csv`) so student data is never committed. Keep `data/tests.json` and `data/examiners.json` in the repo — they hold the seed tests and default examiner.
