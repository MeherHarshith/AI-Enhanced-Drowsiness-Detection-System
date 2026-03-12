"""
Unit tests for EAR/MAR calculations and Head Pose Estimator.
Run with:  pytest tests/
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.ear_calculator import calculate_ear, calculate_mar, perclos
from utils.head_pose import HeadPoseEstimator


# ─────────────────────────────────────────────
# EAR Tests
# ─────────────────────────────────────────────

class TestEAR:
    def _open_eye(self):
        """Approximate open-eye landmarks (EAR ≈ 0.30)."""
        return np.array([
            [0, 0], [1, 2], [3, 2],
            [4, 0], [3,-2], [1,-2],
        ], dtype=float)

    def _closed_eye(self):
        """Approximate closed-eye landmarks (EAR ≈ 0.05)."""
        return np.array([
            [0, 0], [1, 0.2], [3, 0.2],
            [4, 0], [3,-0.2], [1,-0.2],
        ], dtype=float)

    def test_open_eye_above_threshold(self):
        ear = calculate_ear(self._open_eye())
        assert ear > 0.25, f"Expected EAR > 0.25 for open eye, got {ear:.3f}"

    def test_closed_eye_below_threshold(self):
        ear = calculate_ear(self._closed_eye())
        assert ear < 0.25, f"Expected EAR < 0.25 for closed eye, got {ear:.3f}"

    def test_ear_non_negative(self):
        eye = self._open_eye()
        assert calculate_ear(eye) >= 0

    def test_ear_zero_division_safety(self):
        zero_eye = np.zeros((6, 2), dtype=float)
        ear = calculate_ear(zero_eye)
        assert ear == 0.0


# ─────────────────────────────────────────────
# PERCLOS Tests
# ─────────────────────────────────────────────

class TestPERCLOS:
    def test_all_open(self):
        history = [0.30] * 60
        assert perclos(history) == 0.0

    def test_all_closed(self):
        history = [0.20] * 60
        assert perclos(history) == 1.0

    def test_half_closed(self):
        history = [0.20] * 30 + [0.30] * 30
        p = perclos(history)
        assert abs(p - 0.5) < 1e-6

    def test_empty_history(self):
        assert perclos([]) == 0.0


# ─────────────────────────────────────────────
# MAR Tests
# ─────────────────────────────────────────────

class TestMAR:
    def _closed_mouth(self):
        """20-point closed mouth polygon."""
        pts = np.zeros((20, 2), dtype=float)
        # Outer lip: approximate ellipse, width=60, height=10
        for i in range(12):
            angle = 2 * np.pi * i / 12
            pts[i] = [30 * np.cos(angle), 5 * np.sin(angle)]
        # Inner lip: same shape, smaller
        for i in range(8):
            angle = 2 * np.pi * i / 8
            pts[12 + i] = [20 * np.cos(angle), 3 * np.sin(angle)]
        return pts

    def test_closed_mouth_below_threshold(self):
        mar = calculate_mar(self._closed_mouth())
        assert mar < 0.65, f"Expected MAR < 0.65 for closed mouth, got {mar:.3f}"


# ─────────────────────────────────────────────
# HeadPoseEstimator Tests
# ─────────────────────────────────────────────

class TestHeadPoseEstimator:
    def _dummy_landmarks(self):
        """Generate plausible 68 landmarks centred at (320, 240)."""
        rng = np.random.default_rng(42)
        base = np.array([[320, 240]], dtype=float)
        offsets = rng.uniform(-80, 80, (68, 2))
        return (base + offsets).astype(float)

    def test_returns_three_floats(self):
        estimator = HeadPoseEstimator()
        lm = self._dummy_landmarks()
        result = estimator.estimate(lm, frame_shape=(480, 640, 3))
        assert len(result) == 3
        for val in result:
            assert isinstance(val, float)

    def test_angles_in_reasonable_range(self):
        estimator = HeadPoseEstimator()
        lm = self._dummy_landmarks()
        pitch, yaw, roll = estimator.estimate(lm, frame_shape=(480, 640, 3))
        # Rough sanity: angles should be within ±180 degrees
        for angle in (pitch, yaw, roll):
            assert -180 <= angle <= 180, f"Angle out of range: {angle}"
