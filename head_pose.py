"""
Head Pose Estimation using solvePnP.

Estimates pitch (nodding), yaw (shaking), and roll (tilting)
from dlib 68-point facial landmarks.
"""

import cv2
import numpy as np


# 3-D reference model points (generic human face, metric units)
MODEL_POINTS = np.array([
    (  0.0,    0.0,    0.0),   # Nose tip           — point 30
    (  0.0,  -330.0, -65.0),   # Chin               — point  8
    (-225.0,  170.0,-135.0),   # Left eye corner    — point 36
    ( 225.0,  170.0,-135.0),   # Right eye corner   — point 45
    (-150.0, -150.0,-125.0),   # Left mouth corner  — point 48
    ( 150.0, -150.0,-125.0),   # Right mouth corner — point 54
], dtype=np.float64)

# Corresponding dlib landmark indices
MODEL_LANDMARK_IDX = [30, 8, 36, 45, 48, 54]


class HeadPoseEstimator:
    """
    Estimates 3-D head orientation (pitch / yaw / roll) from 2-D landmarks.

    Usage
    -----
    estimator = HeadPoseEstimator()
    pitch, yaw, roll = estimator.estimate(landmarks_np, frame_shape)
    """

    def __init__(self):
        self._camera_matrix = None
        self._dist_coeffs   = np.zeros((4, 1), dtype=np.float64)

    def _build_camera_matrix(self, frame_shape):
        """Build a simple pinhole camera matrix from frame dimensions."""
        h, w = frame_shape[:2]
        focal_length = w
        center = (w / 2, h / 2)
        return np.array([
            [focal_length, 0,            center[0]],
            [0,            focal_length, center[1]],
            [0,            0,            1         ],
        ], dtype=np.float64)

    def estimate(self, landmarks: np.ndarray, frame_shape: tuple):
        """
        Estimate head pose angles.

        Parameters
        ----------
        landmarks   : np.ndarray, shape (68, 2)
            dlib 68 facial landmarks in (x, y) pixel coordinates.
        frame_shape : tuple (height, width, channels)

        Returns
        -------
        pitch : float  — nodding (degrees, positive = looking down)
        yaw   : float  — turning (degrees, positive = turning right)
        roll  : float  — tilting (degrees)
        """
        if self._camera_matrix is None or self._camera_matrix[0, 2] != frame_shape[1] / 2:
            self._camera_matrix = self._build_camera_matrix(frame_shape)

        image_points = np.array(
            [landmarks[i] for i in MODEL_LANDMARK_IDX],
            dtype=np.float64
        )

        success, rotation_vec, translation_vec = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            self._camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return 0.0, 0.0, 0.0

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        pose_mat        = cv2.hconcat([rotation_mat, translation_vec])
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(pose_mat)

        pitch = float(euler[0])
        yaw   = float(euler[1])
        roll  = float(euler[2])

        return pitch, yaw, roll

    def draw_axes(self, frame, landmarks, frame_shape):
        """
        Draw 3-D orientation axes on the frame for visual debugging.
        """
        if self._camera_matrix is None:
            self._camera_matrix = self._build_camera_matrix(frame_shape)

        image_points = np.array(
            [landmarks[i] for i in MODEL_LANDMARK_IDX],
            dtype=np.float64
        )
        success, rotation_vec, translation_vec = cv2.solvePnP(
            MODEL_POINTS, image_points,
            self._camera_matrix, self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return frame

        axis_length = 100.0
        axis_3d = np.float32([
            [axis_length, 0, 0],
            [0, axis_length, 0],
            [0, 0, axis_length],
            [0, 0, 0],
        ])
        axis_2d, _ = cv2.projectPoints(
            axis_3d, rotation_vec, translation_vec,
            self._camera_matrix, self._dist_coeffs
        )
        nose  = tuple(axis_2d[3].ravel().astype(int))
        x_end = tuple(axis_2d[0].ravel().astype(int))
        y_end = tuple(axis_2d[1].ravel().astype(int))
        z_end = tuple(axis_2d[2].ravel().astype(int))

        cv2.line(frame, nose, x_end, (0,   0,   255), 2)   # X — red
        cv2.line(frame, nose, y_end, (0,   255, 0  ), 2)   # Y — green
        cv2.line(frame, nose, z_end, (255, 0,   0  ), 2)   # Z — blue
        return frame
