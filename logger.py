"""
Logging utilities for the Drowsiness Detection System.
"""

import logging
import os
import csv
import time
from datetime import datetime


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Create a named logger with console + rotating file handler.

    Parameters
    ----------
    name  : str   Logger name (typically the class name).
    level : int   Logging level (default INFO).

    Returns
    -------
    logging.Logger
    """
    os.makedirs("logs", exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:          # avoid adding duplicate handlers
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    log_filename = os.path.join(
        "logs",
        f"drowsiness_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    fh = logging.FileHandler(log_filename, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


class DrowsinessLogger:
    """
    Logs individual drowsiness events to a CSV file for post-session analysis.

    Columns
    -------
    timestamp, session_elapsed_s, ear, mar, pitch, yaw,
    drowsy, yawning, head_nodding
    """

    CSV_HEADER = [
        "timestamp", "session_elapsed_s",
        "ear", "mar", "pitch", "yaw",
        "drowsy", "yawning", "head_nodding",
    ]

    def __init__(self):
        os.makedirs("logs", exist_ok=True)
        self._csv_path = os.path.join(
            "logs",
            f"events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        # Write CSV header
        with open(self._csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.CSV_HEADER)

        self._logger = setup_logger("DrowsinessLogger")
        self._logger.info(f"Event log: {self._csv_path}")

    def log_event(self, status: dict, elapsed: float):
        """
        Append one row to the CSV for a detected drowsiness event.

        Parameters
        ----------
        status  : dict   Status dict from the detector.
        elapsed : float  Session time in seconds.
        """
        row = [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            round(elapsed, 2),
            status.get("ear", 0.0),
            status.get("mar", 0.0),
            status.get("pitch", 0.0),
            status.get("yaw", 0.0),
            int(status.get("drowsy", False)),
            int(status.get("yawning", False)),
            int(status.get("head_nodding", False)),
        ]
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)
