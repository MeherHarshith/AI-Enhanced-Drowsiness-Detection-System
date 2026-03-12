"""
AI-Enhanced Drowsiness Detection System
Main detection module using EAR, Head Pose Estimation, and Facial Landmarks (dlib)
"""

import cv2
import dlib
import numpy as np
import time
import logging
import os
from scipy.spatial import distance as dist
from imutils import face_utils
from collections import deque

from utils.ear_calculator import calculate_ear, calculate_mar
from utils.head_pose import HeadPoseEstimator
from utils.alert_system import AlertSystem
from utils.logger import setup_logger, DrowsinessLogger

# ─────────────────────────────────────────────
# Configuration Constants
# ─────────────────────────────────────────────
EAR_THRESHOLD       = 0.25    # Eye Aspect Ratio below this = drowsy
MAR_THRESHOLD       = 0.65    # Mouth Aspect Ratio above this = yawning
EAR_CONSEC_FRAMES   = 20      # Consecutive frames below EAR threshold to trigger alert
YAWN_CONSEC_FRAMES  = 15      # Consecutive frames above MAR threshold to trigger alert
PITCH_THRESHOLD     = 15      # Head pitch (nodding) threshold in degrees
YAW_THRESHOLD       = 30      # Head yaw threshold in degrees

# Landmark indices for dlib 68-point model
LEFT_EYE_IDX  = (42, 48)
RIGHT_EYE_IDX = (36, 42)
MOUTH_IDX     = (48, 68)

PREDICTOR_PATH = "models/shape_predictor_68_face_landmarks.dat"


class DrowsinessDetector:
    """
    Core class for real-time drowsiness detection.
    Combines EAR analysis, yawn detection, and head pose estimation.
    """

    def __init__(self, camera_index=0, predictor_path=PREDICTOR_PATH):
        self.logger = setup_logger("DrowsinessDetector")
        self.logger.info("Initializing Drowsiness Detection System...")

        # Validate model file
        if not os.path.exists(predictor_path):
            self.logger.error(
                f"Shape predictor not found at '{predictor_path}'. "
                "Download it from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
            )
            raise FileNotFoundError(f"Model file not found: {predictor_path}")

        # dlib detectors
        self.detector  = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

        # Landmark slices
        (self.lStart, self.lEnd) = LEFT_EYE_IDX
        (self.rStart, self.rEnd) = RIGHT_EYE_IDX
        (self.mStart, self.mEnd) = MOUTH_IDX

        # Frame counters
        self.ear_counter  = 0
        self.yawn_counter = 0
        self.total_blinks = 0
        self.total_yawns  = 0

        # Rolling EAR history for trend analysis
        self.ear_history = deque(maxlen=90)

        # Sub-modules
        self.head_pose   = HeadPoseEstimator()
        self.alert       = AlertSystem()
        self.drowsy_log  = DrowsinessLogger()

        # Camera
        self.camera_index = camera_index
        self.cap = None

        self.logger.info("System initialized successfully.")

    # ─────────────────────────────────────────
    # Detection logic
    # ─────────────────────────────────────────

    def _process_frame(self, frame):
        """
        Analyse a single frame and return annotated frame + status dict.
        """
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects  = self.detector(gray, 0)
        status = {
            "faces_detected": len(rects),
            "drowsy":         False,
            "yawning":        False,
            "head_nodding":   False,
            "ear":            0.0,
            "mar":            0.0,
            "pitch":          0.0,
            "yaw":            0.0,
        }

        for rect in rects:
            shape      = self.predictor(gray, rect)
            shape_np   = face_utils.shape_to_np(shape)

            # ── Eye Aspect Ratio ──────────────────────
            left_eye   = shape_np[self.lStart:self.lEnd]
            right_eye  = shape_np[self.rStart:self.rEnd]
            left_ear   = calculate_ear(left_eye)
            right_ear  = calculate_ear(right_eye)
            ear        = (left_ear + right_ear) / 2.0
            status["ear"] = round(ear, 3)
            self.ear_history.append(ear)

            # ── Mouth Aspect Ratio (yawn) ─────────────
            mouth      = shape_np[self.mStart:self.mEnd]
            mar        = calculate_mar(mouth)
            status["mar"] = round(mar, 3)

            # ── Head Pose ─────────────────────────────
            pitch, yaw, roll = self.head_pose.estimate(shape_np, frame.shape)
            status["pitch"] = round(pitch, 1)
            status["yaw"]   = round(yaw, 1)

            # ── Drowsiness decision ───────────────────
            if ear < EAR_THRESHOLD:
                self.ear_counter += 1
                if self.ear_counter >= EAR_CONSEC_FRAMES:
                    status["drowsy"] = True
            else:
                if self.ear_counter >= EAR_CONSEC_FRAMES:
                    self.total_blinks += 1
                self.ear_counter = 0

            if mar > MAR_THRESHOLD:
                self.yawn_counter += 1
                if self.yawn_counter >= YAWN_CONSEC_FRAMES:
                    status["yawning"] = True
            else:
                if self.yawn_counter >= YAWN_CONSEC_FRAMES:
                    self.total_yawns += 1
                self.yawn_counter = 0

            if abs(pitch) > PITCH_THRESHOLD:
                status["head_nodding"] = True

            # ── Draw landmarks & convex hulls ─────────
            self._draw_eye_contours(frame, left_eye, right_eye)
            self._draw_mouth_contour(frame, mouth)

        return frame, status

    # ─────────────────────────────────────────
    # Drawing helpers
    # ─────────────────────────────────────────

    def _draw_eye_contours(self, frame, left_eye, right_eye):
        for eye in (left_eye, right_eye):
            hull = cv2.convexHull(eye)
            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 1)

    def _draw_mouth_contour(self, frame, mouth):
        hull = cv2.convexHull(mouth)
        cv2.drawContours(frame, [hull], -1, (0, 255, 255), 1)

    def _draw_hud(self, frame, status, elapsed):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (280, 190), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        lines = [
            f"Faces  : {status['faces_detected']}",
            f"EAR    : {status['ear']:.3f}  (thr={EAR_THRESHOLD})",
            f"MAR    : {status['mar']:.3f}  (thr={MAR_THRESHOLD})",
            f"Pitch  : {status['pitch']:.1f} deg",
            f"Yaw    : {status['yaw']:.1f} deg",
            f"Blinks : {self.total_blinks}",
            f"Yawns  : {self.total_yawns}",
            f"Time   : {elapsed:.0f}s",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (10, 20 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # Alert banners
        alerts = []
        if status["drowsy"]:
            alerts.append(("DROWSY! WAKE UP!", (0, 0, 255)))
        if status["yawning"]:
            alerts.append(("YAWNING DETECTED", (0, 165, 255)))
        if status["head_nodding"]:
            alerts.append(("HEAD NODDING!", (0, 100, 255)))

        for idx, (msg, colour) in enumerate(alerts):
            cv2.putText(frame, msg,
                        (w // 2 - 160, 50 + idx * 45),
                        cv2.FONT_HERSHEY_DUPLEX, 1.1, colour, 3)

    # ─────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────

    def run(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.logger.error("Cannot open camera. Check the camera index.")
            return

        self.logger.info("Camera opened. Press 'q' to quit.")
        start_time = time.time()

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    self.logger.warning("Failed to grab frame.")
                    break

                frame, status = self._process_frame(frame)
                elapsed = time.time() - start_time
                self._draw_hud(frame, status, elapsed)

                # Alerts
                if status["drowsy"] or status["yawning"] or status["head_nodding"]:
                    self.alert.trigger(status)
                    self.drowsy_log.log_event(status, elapsed)
                else:
                    self.alert.reset()

                cv2.imshow("AI Drowsiness Detection System", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.alert.cleanup()
            self.logger.info(
                f"Session ended. Blinks: {self.total_blinks}, Yawns: {self.total_yawns}"
            )


if __name__ == "__main__":
    detector = DrowsinessDetector(camera_index=0)
    detector.run()
