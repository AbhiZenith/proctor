# Proctor — AI cheating-detection exam system

Run: `pip install -r requirements.txt && python app.py` → http://127.0.0.1:5000

Default logins: `admin / admin123` (/admin/login), `examiner1 / examiner123` (/examiner/login).
Change these before real use.

## Who does what
- **Admin** — adds/removes students and any number of examiners; can switch any test on/off.
- **Examiner** — "My Tests": creates tests (questions, duration, shuffle, attempts per student,
  safe alert score), publishes/unpublishes, edits, deletes. "Sessions": reviews attempts on their
  own tests and decides: *Valid — release result* or *Invalid — withhold result*.
- **Student** — Tests (published ones) and **My Results** (every past attempt + released scores).

## Alert score
Every proctoring event adds points (tune in `app.py`, top: `VIOLATION_WEIGHTS`):

| Event | Points |
|---|---|
| No face / looking away | 1 |
| Second person in frame | 2 |
| Phone / book | 2 |
| Talking | 1 |
| Left tab / window / fullscreen | 3 |

A condition that keeps going scores once per `ALERT_COOLDOWN_SECONDS` (10 s).
Each test has a **safe alert score**: when a student reaches it the exam ends automatically
(status *terminated*). Below it, the examiner decides. Set it to 0 to disable auto-termination.

## Tab / window control
Browsers cannot physically block tab switching. The exam page instead: requires fullscreen,
detects tab-hidden / window-blur / fullscreen-exit (server-scored), blocks right-click, copy/paste,
F12/Ctrl+U/etc., and warns on reload/back. For a true lockdown use Safe Exam Browser or similar.

## Notes
- Refreshing the exam page resumes the same attempt with the same clock.
- Removing an examiner keeps their tests; those become "shared" and any examiner can adopt them.
- `/check-result` (public roll-number lookup) now redirects to the logged-in **My Results** page.


## Deploying (Railway / Render / Hugging Face Spaces / any Docker host)
- Works with the **latest mediapipe** (uses the Tasks API, no version pin). `requirements.txt` has no pins.
- `Dockerfile` pre-downloads the face-landmark model and YOLO weights at build time (falls back to first-use download).
- Set env vars on the host: `SECRET_KEY` (random string, required for real use), optionally `DEFAULT_EXAMINER_PASSWORD`.
- The app listens on `0.0.0.0:$PORT` (default 5000). Hugging Face Spaces: set the Space port to 7860 or define `PORT=7860`.
- If the server shows "Internal Server Error", the real traceback is in the host's **runtime/deploy logs** (debug mode is off).
- `.gitignore` excludes only runtime data (students, sessions, logs). Keep `data/tests.json` and `data/examiners.json` in git.
- Data is stored in JSON files on local disk: on hosts with ephemeral storage, registrations/results reset on every redeploy/restart.
- HTTPS is required for camera/mic access (all the hosts above provide it).
- Change the admin password (`ADMIN_PASSWORD` in app.py) and the default examiner password before real use.
