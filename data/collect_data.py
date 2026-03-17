"""
collect_data.py
---------------
Webcam-based data collection tool for ASL landmarks.
Captures MediaPipe hand landmarks and saves as .npy files
for each sign class.

Usage:
    python data/collect_data.py
    python data/collect_data.py --sign A --samples 200
"""

import cv2
import numpy as np
import os
import sys
import time
import argparse

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.hand_detector import HandDetector
from utils.preprocessor import LandmarkPreprocessor


SIGNS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "HELLO", "THANK_YOU", "YES", "NO", "PLEASE"
]


def collect_sign(sign: str, num_samples: int = 200, output_dir: str = "data"):
    """
    Collect landmark samples for a single sign class.

    Args:
        sign: Sign label (e.g., "A" or "HELLO")
        num_samples: Number of samples to collect
        output_dir: Directory to save .npy files
    """
    save_dir = os.path.join(output_dir, sign)
    os.makedirs(save_dir, exist_ok=True)

    detector = HandDetector()
    preprocessor = LandmarkPreprocessor()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Collect] Error: Cannot open webcam.")
        return

    collected = 0
    collecting = False

    print(f"\n[Collect] Ready to collect '{sign}'")
    print("Press SPACE to start/stop collecting, Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        annotated, landmarks = detector.detect(frame)

        # Status overlay
        status_color = (0, 255, 0) if collecting else (0, 165, 255)
        status_text = f"COLLECTING: {collected}/{num_samples}" if collecting else "READY - Press SPACE"

        cv2.rectangle(annotated, (0, 0), (640, 50), (0, 0, 0), -1)
        cv2.putText(annotated, f"Sign: {sign} | {status_text}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        # Progress bar
        if num_samples > 0:
            progress = int((collected / num_samples) * 620)
            cv2.rectangle(annotated, (10, 55), (10 + progress, 70), (0, 255, 0), -1)
            cv2.rectangle(annotated, (10, 55), (630, 70), (255, 255, 255), 1)

        if collecting and landmarks is not None:
            lm_array = detector.extract_landmarks(landmarks)
            if lm_array is not None:
                normalized = preprocessor.normalize(lm_array)
                filename = os.path.join(save_dir, f"frame_{collected}.npy")
                np.save(filename, normalized)
                collected += 1

                if collected >= num_samples:
                    print(f"[Collect] Completed '{sign}' — {collected} samples saved.")
                    collecting = False
                    break

        cv2.imshow("ASL Data Collection", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            collecting = not collecting
            if collecting:
                print(f"[Collect] Started collecting '{sign}'...")
        elif key == ord("q"):
            print("[Collect] Quit.")
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    print(f"[Collect] Saved {collected} samples to {save_dir}/")


def collect_all(num_samples: int = 200, output_dir: str = "data"):
    """Collect data for all signs sequentially."""
    print(f"\n[Collect] Will collect {num_samples} samples for {len(SIGNS)} signs.")
    print("Signs:", SIGNS)
    print("\nPress ENTER to start each sign, Q to skip.\n")

    for sign in SIGNS:
        user_input = input(f"Ready to collect '{sign}'? (Enter / 'q' to skip): ").strip().lower()
        if user_input == "q":
            print(f"[Collect] Skipping '{sign}'")
            continue
        collect_sign(sign, num_samples, output_dir)

    print("\n[Collect] All done! Run: python models/train.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect ASL training data")
    parser.add_argument("--sign", type=str, default=None,
                        help="Specific sign to collect (default: all)")
    parser.add_argument("--samples", type=int, default=200,
                        help="Number of samples per sign")
    parser.add_argument("--output", type=str, default="data",
                        help="Output directory")

    args = parser.parse_args()

    if args.sign:
        collect_sign(args.sign.upper(), args.samples, args.output)
    else:
        collect_all(args.samples, args.output)

