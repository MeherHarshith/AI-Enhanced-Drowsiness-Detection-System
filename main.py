"""
AI-Enhanced Drowsiness Detection System
Entry point — run from project root:

    python main.py
    python main.py --camera 1
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.drowsiness_detector import DrowsinessDetector


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI-Enhanced Drowsiness Detection System"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (default: 0)"
    )
    parser.add_argument(
        "--predictor", type=str,
        default="models/shape_predictor_68_face_landmarks.dat",
        help="Path to dlib 68-point shape predictor model"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    detector = DrowsinessDetector(
        camera_index=args.camera,
        predictor_path=args.predictor,
    )
    detector.run()
