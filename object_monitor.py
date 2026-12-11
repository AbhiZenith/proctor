"""
object_monitor.py

Object detection module for the AI Cheating Detection System.
Uses a pretrained YOLOv8n model (trained on COCO, which already includes
"cell phone" and "book" as classes) to flag prohibited items in frame.

First run will automatically download the small yolov8n.pt weights file
(~6MB) via the ultralytics library — this requires an internet connection
once, the first time you run it.

Usage:
    from object_monitor import ObjectMonitor
    monitor = ObjectMonitor(log_path="session.csv")
    status, annotated_frame = monitor.analyze_frame(frame)
"""

import time
import cv2

from session_logger import SessionLogger

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


class ObjectMonitor:
    # Only flag items that are realistically exam-prohibited.
    # (COCO has ~80 classes; "laptop" is deliberately excluded since the
    # exam itself usually runs on a laptop.)
    TARGET_CLASSES = {"cell phone", "book"}

    def __init__(self,
                 model_path="yolov8n.pt",
                 confidence=0.30,
                 sustain_threshold=1.0,
                 log_path="cheating_log.csv",
                 logger=None):
        """
        confidence        : minimum detection confidence (0-1) to count a detection.
                             Lowered to 0.30 by default — YOLOv8n's "book" class in
                             particular is a weak detector on a single handheld book
                             (it was trained mostly on bookshelves/stacks), so a high
                             threshold causes real misses. "cell phone" is far more
                             reliable and would still work fine even at a higher value.
        sustain_threshold : seconds an object must be continuously visible
                             before it's logged as an ALERT (filters out a
                             hand briefly passing through frame)
        """
        self.enabled = ULTRALYTICS_AVAILABLE
        self.confidence = confidence
        self.sustain_threshold = sustain_threshold
        self.logger = logger if logger is not None else SessionLogger(log_path)
        self._seen_since = {}  # class_name -> time first seen continuously

        self._model_path = model_path
        self.model = None  # loaded lazily on the first frame, not at startup

    def _get_model(self):
        """Load YOLO (and pull torch into memory) on first use instead of at
        __init__. Keeps container startup light so memory-capped hosts don't
        OOM-kill the app before it answers a health check."""
        if self.model is None:
            self.model = YOLO(self._model_path)
        return self.model

    def analyze_frame(self, frame):
        if not self.enabled:
            # ultralytics not installed — degrade gracefully instead of crashing
            cv2.putText(frame, "Object detection unavailable (ultralytics not installed)",
                        (10, frame.shape[0] - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            return "Object detection: unavailable", frame

        if frame is None:
            return "ERROR: No frame received", frame

        try:
            model = self._get_model()
            results = model(frame, verbose=False)[0]
        except Exception as e:
            return f"ERROR in object detection: {e}", frame

        detected_now = set()

        for box in results.boxes:
            cls_id = int(box.cls[0])
            name = model.names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            if name in self.TARGET_CLASSES and conf >= self.confidence:
                detected_now.add(name)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{name} {conf:.2f}", (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        now = time.time()
        alerts = []

        # Update sustained-detection timers
        for name in list(self._seen_since.keys()):
            if name not in detected_now:
                del self._seen_since[name]

        for name in detected_now:
            if name not in self._seen_since:
                self._seen_since[name] = now
            elapsed = now - self._seen_since[name]
            if elapsed >= self.sustain_threshold:
                alerts.append(name)

        if alerts:
            status = f"ALERT: {', '.join(sorted(alerts))} detected"
            self.logger.log("object", ",".join(sorted(alerts)), status)
            status_color = (0, 0, 255)
        elif detected_now:
            status = f"Possible {', '.join(sorted(detected_now))} in frame"
            status_color = (0, 165, 255)
        else:
            status = "OK"
            status_color = (0, 255, 0)

        cv2.putText(frame, f"Objects: {status}", (10, frame.shape[0] - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

        return status, frame
