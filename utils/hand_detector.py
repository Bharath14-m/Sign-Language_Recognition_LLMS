"""
hand_detector.py
----------------
MediaPipe-based hand landmark detector.
Extracts 21 3D keypoints from hand images.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple, List


class HandDetector:
    """
    Wraps MediaPipe Hands for landmark detection.
    Follows OOP principles with clean interface.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5
    ):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[List]]:
        """
        Detect hand landmarks in a frame.

        Args:
            frame: BGR image from OpenCV

        Returns:
            Tuple of (annotated_frame, landmarks_list or None)
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        landmarks = None
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
            landmarks = results.multi_hand_landmarks

        return frame, landmarks

    def extract_landmarks(self, landmarks) -> Optional[np.ndarray]:
        """
        Extract normalized landmark coordinates as flat array.

        Returns:
            numpy array of shape (63,) — 21 landmarks x (x, y, z)
            or None if no landmarks detected
        """
        if landmarks is None:
            return None

        hand = landmarks[0]
        coords = []
        for lm in hand.landmark:
            coords.extend([lm.x, lm.y, lm.z])

        return np.array(coords, dtype=np.float32)

    def get_bounding_box(self, landmarks, frame_shape: Tuple) -> Optional[Tuple]:
        """
        Get bounding box around detected hand.

        Returns:
            (x_min, y_min, x_max, y_max) or None
        """
        if landmarks is None:
            return None

        h, w = frame_shape[:2]
        hand = landmarks[0]

        x_coords = [lm.x * w for lm in hand.landmark]
        y_coords = [lm.y * h for lm in hand.landmark]

        padding = 20
        x_min = max(0, int(min(x_coords)) - padding)
        y_min = max(0, int(min(y_coords)) - padding)
        x_max = min(w, int(max(x_coords)) + padding)
        y_max = min(h, int(max(y_coords)) + padding)

        return (x_min, y_min, x_max, y_max)

    def close(self):
        """Release MediaPipe resources."""
        self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
