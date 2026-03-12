"""
Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) calculations.

EAR formula (Soukupová & Čech, 2016):
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

where p1..p6 are the six eye landmark points (clockwise from left corner).
"""

import numpy as np
from scipy.spatial import distance as dist


def calculate_ear(eye: np.ndarray) -> float:
    """
    Compute the Eye Aspect Ratio for a single eye.

    Parameters
    ----------
    eye : np.ndarray, shape (6, 2)
        Six (x, y) landmark coordinates for one eye.

    Returns
    -------
    float
        EAR value in range [0, ~0.4].  Values < 0.25 typically indicate
        a closed eye.
    """
    # Vertical distances
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    # Horizontal distance
    C = dist.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C) if C != 0 else 0.0
    return ear


def calculate_mar(mouth: np.ndarray) -> float:
    """
    Compute the Mouth Aspect Ratio for yawn detection.

    Parameters
    ----------
    mouth : np.ndarray, shape (20, 2)
        Twenty (x, y) landmark coordinates for the mouth region
        (dlib landmarks 48-67).

    Returns
    -------
    float
        MAR value.  Values > 0.65 typically indicate a yawn.
    """
    # Vertical mouth distances (inner lip)
    A = dist.euclidean(mouth[13], mouth[19])  # top-center ↔ bottom-center
    B = dist.euclidean(mouth[14], mouth[18])
    C = dist.euclidean(mouth[15], mouth[17])
    # Horizontal mouth distance
    D = dist.euclidean(mouth[12], mouth[16])

    mar = (A + B + C) / (3.0 * D) if D != 0 else 0.0
    return mar


def perclos(ear_history: list, threshold: float = 0.25) -> float:
    """
    Compute PERCLOS (Percentage of Eye Closure) over a rolling window.

    PERCLOS is the fraction of time the eye is at least 80 % closed,
    which is a well-validated drowsiness metric.

    Parameters
    ----------
    ear_history : list[float]
        Recent EAR values (typically the last 60–90 frames).
    threshold   : float
        EAR value below which the eye is considered closed.

    Returns
    -------
    float
        PERCLOS in [0, 1].  Values > 0.15 suggest significant drowsiness.
    """
    if not ear_history:
        return 0.0
    closed_frames = sum(1 for e in ear_history if e < threshold)
    return closed_frames / len(ear_history)
