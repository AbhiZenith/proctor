"""
session_logger.py

A shared, unified logger used by FaceMonitor, ObjectMonitor, and the
voice-detection endpoint, so every alert type for a single exam session
ends up in one CSV file, in one consistent format:

    timestamp, type, detail, status

type   -> "face" | "object" | "voice"
detail -> short machine-readable info specific to that alert
           (e.g. "yaw=31.2,pitch=4.1" or "cell phone" or "level=142.0")
status -> the human-readable alert message shown to the examiner
"""

import csv
import os
import datetime


class SessionLogger:
    def __init__(self, log_path):
        self.log_path = log_path
        self._init_log_file()

    def _init_log_file(self):
        if not os.path.isfile(self.log_path):
            with open(self.log_path, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "type", "detail", "status"])

    def log(self, event_type, detail, status):
        try:
            with open(self.log_path, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.datetime.now().isoformat(),
                    event_type,
                    detail,
                    status,
                ])
        except Exception as e:
            print(f"[SessionLogger] Logging failed: {e}")
