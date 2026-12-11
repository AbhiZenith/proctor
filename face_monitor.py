"""
face_monitor.py

Face + head-pose + eye-gaze monitoring module for the AI Cheating
Detection System.

Detects:
  - Face presence / absence
  - Multiple faces
  - Head pose (yaw/pitch) via solvePnP -> "looking away"
  - Eye gaze direction via iris landmarks -> catches someone moving only
    their eyes toward off-screen material without turning their head

Ported to MediaPipe's current Tasks API (mp.tasks.vision.FaceLandmarker).
The older mp.solutions.face_mesh API was removed from the mediapipe package
around version 0.10.31, so this works with current/future mediapipe releases
instead of being pinned to an old one. The landmark geometry (478 points:
468 face mesh + 10 iris, same indices as before) and every threshold and
formula below are unchanged — only how a frame is fed into MediaPipe changed.

The face_landmarker.task model (~3.7MB) is downloaded automatically on first
use and cached in models/ (the Dockerfile also downloads it at build time).

Usage:
    from face_monitor import FaceMonitor
    monitor = FaceMonitor(log_path="session.csv")
    status, annotated_frame = monitor.analyze_frame(frame)
"""

import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core import base_options as mp_base_options

from session_logger import SessionLogger

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def _ensure_model_downloaded(model_path=MODEL_PATH, url=MODEL_URL):
    """Download the FaceLandmarker model if it isn't on disk yet. Raises a
    clear error on failure instead of a cryptic crash inside MediaPipe."""
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
        return model_path
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    try:
        urllib.request.urlretrieve(url, model_path)
    except Exception as e:
        raise RuntimeError(
            f"Could not download the face-landmark model from {url}. "
            f"This needs an internet connection the first time. Original error: {e}"
        )
    return model_path


class FaceMonitor:
    def __init__(self,
                 face_alert_threshold=5,
                 look_away_threshold=3,
                 yaw_threshold=25,
                 pitch_threshold=20,
                 gaze_threshold=0.18,
                 log_path="cheating_log.csv",
                 logger=None,
                 model_path=None):
        """
        gaze_threshold : how far (0-0.5 scale) the iris can drift from the
                         center of the eye before it counts as "looking away"
        logger         : an existing SessionLogger to share with other
                         monitors (object/voice). If None, one is created
                         using log_path.
        """
        resolved_model_path = _ensure_model_downloaded(model_path or MODEL_PATH)

        base_options = mp_base_options.BaseOptions(model_asset_path=resolved_model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=2,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        # detect_for_video() needs strictly increasing timestamps; frames
        # arrive as loose images, so keep our own clock.
        self._start_time = time.monotonic()
        self._last_timestamp_ms = -1

        self.model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ], dtype=np.float64)
        self.landmark_ids = [1, 199, 33, 263, 61, 291]

        # Iris + eye-corner indices (the default model always outputs all 478).
        self.LEFT_IRIS = 468
        self.LEFT_EYE_OUTER = 33
        self.LEFT_EYE_INNER = 133
        self.RIGHT_IRIS = 473
        self.RIGHT_EYE_INNER = 362
        self.RIGHT_EYE_OUTER = 263

        self.face_alert_threshold = face_alert_threshold
        self.look_away_threshold = look_away_threshold
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self.gaze_threshold = gaze_threshold

        self.no_face_start = None
        self.looking_away_start = None

        self.logger = logger if logger is not None else SessionLogger(log_path)

    # ---------------- Eye gaze ----------------
    def _estimate_gaze_offset(self, landmarks, w, h):
        """
        Signed offset roughly in [-0.5, 0.5]: how far the irises have drifted
        from the center of the eyes. 0 = straight ahead, negative = left,
        positive = right. None if landmarks are unavailable/unstable.
        """
        try:
            def pt(idx):
                lm = landmarks[idx]
                return np.array([lm.x * w, lm.y * h])

            left_iris = pt(self.LEFT_IRIS)
            left_outer = pt(self.LEFT_EYE_OUTER)
            left_inner = pt(self.LEFT_EYE_INNER)
            right_iris = pt(self.RIGHT_IRIS)
            right_inner = pt(self.RIGHT_EYE_INNER)
            right_outer = pt(self.RIGHT_EYE_OUTER)

            def ratio(iris, corner_a, corner_b):
                span = corner_b[0] - corner_a[0]
                if abs(span) < 1e-3:
                    return None
                r = (iris[0] - corner_a[0]) / span
                return r - 0.5  # center at 0

            left_ratio = ratio(left_iris, left_outer, left_inner)
            right_ratio = ratio(right_iris, right_inner, right_outer)

            valid = [r for r in (left_ratio, right_ratio) if r is not None]
            if not valid:
                return None
            return sum(valid) / len(valid)
        except Exception:
            return None

    # ---------------- Core analysis ----------------
    def analyze_frame(self, frame):
        if frame is None:
            return "ERROR: No frame received", frame

        try:
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int((time.monotonic() - self._start_time) * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms

            results = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as e:
            return f"ERROR: {e}", frame

        status = "OK"
        status_color = (0, 255, 0)
        yaw_deg = None
        pitch_deg = None
        gaze_offset = None

        face_count = len(results.face_landmarks) if results.face_landmarks else 0

        if face_count == 0:
            if self.no_face_start is None:
                self.no_face_start = time.time()
            elapsed = time.time() - self.no_face_start
            if elapsed > self.face_alert_threshold:
                status = f"ALERT: No face for {int(elapsed)}s"
                status_color = (0, 0, 255)
                self.logger.log("face", "face_count=0", status)
            else:
                status = "No face detected"
                status_color = (0, 165, 255)

        elif face_count > 1:
            self.no_face_start = None
            self.looking_away_start = None
            status = "ALERT: Multiple faces detected"
            status_color = (0, 0, 255)
            self.logger.log("face", f"face_count={face_count}", status)

        else:
            self.no_face_start = None
            try:
                landmarks = results.face_landmarks[0]
                image_points = np.array(
                    [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in self.landmark_ids],
                    dtype=np.float64
                )

                focal_length = w
                center = (w / 2, h / 2)
                camera_matrix = np.array([
                    [focal_length, 0, center[0]],
                    [0, focal_length, center[1]],
                    [0, 0, 1]
                ], dtype=np.float64)
                dist_coeffs = np.zeros((4, 1))

                success_pnp, rotation_vector, translation_vector = cv2.solvePnP(
                    self.model_points, image_points, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
                if not success_pnp:
                    raise ValueError("solvePnP failed to converge")

                rmat, _ = cv2.Rodrigues(rotation_vector)
                sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
                singular = sy < 1e-6
                if not singular:
                    pitch = np.arctan2(-rmat[2, 0], sy)
                    yaw = np.arctan2(rmat[1, 0], rmat[0, 0])
                else:
                    pitch = np.arctan2(-rmat[2, 0], sy)
                    yaw = 0

                yaw_deg = np.degrees(yaw)
                pitch_deg = np.degrees(pitch)

                nose_end_point2D, _ = cv2.projectPoints(
                    np.array([(0.0, 0.0, 500.0)]), rotation_vector, translation_vector,
                    camera_matrix, dist_coeffs)
                p1 = (int(image_points[0][0]), int(image_points[0][1]))
                p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
                cv2.line(frame, p1, p2, (255, 0, 0), 2)

                gaze_offset = self._estimate_gaze_offset(landmarks, w, h)

                head_turned = (abs(yaw_deg) > self.yaw_threshold or
                               abs(pitch_deg) > self.pitch_threshold)
                eyes_diverted = (gaze_offset is not None and
                                  abs(gaze_offset) > self.gaze_threshold)

                is_looking_away = head_turned or eyes_diverted

                if is_looking_away:
                    if self.looking_away_start is None:
                        self.looking_away_start = time.time()
                    elapsed_away = time.time() - self.looking_away_start
                    if elapsed_away > self.look_away_threshold:
                        reason = "head turned" if head_turned else "eyes diverted"
                        status = f"ALERT: Looking away ({reason}, {int(elapsed_away)}s)"
                        status_color = (0, 0, 255)
                        detail = f"yaw={yaw_deg:.1f},pitch={pitch_deg:.1f},gaze={gaze_offset if gaze_offset is not None else 'NA'}"
                        self.logger.log("face", detail, status)
                    else:
                        status = "Looking away"
                        status_color = (0, 165, 255)
                else:
                    self.looking_away_start = None
                    status = "OK"
                    status_color = (0, 255, 0)

                gaze_txt = f"{gaze_offset:.2f}" if gaze_offset is not None else "NA"
                cv2.putText(frame, f"Yaw:{yaw_deg:.1f} Pitch:{pitch_deg:.1f} Gaze:{gaze_txt}",
                            (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            except Exception as e:
                status = f"ERROR in pose estimation: {e}"
                status_color = (0, 0, 255)

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, status_color, 2)

        return status, frame

    def release(self):
        self.landmarker.close()


if __name__ == "__main__":
    monitor = FaceMonitor()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        exit()

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        status, annotated_frame = monitor.analyze_frame(frame)
        cv2.imshow("Face + Gaze Monitor (standalone test)", annotated_frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    monitor.release()
    cv2.destroyAllWindows()
