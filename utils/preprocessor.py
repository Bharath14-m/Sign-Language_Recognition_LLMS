"""
preprocessor.py
---------------
Landmark preprocessing and normalization utilities.
Prepares raw MediaPipe output for model inference.
"""

import numpy as np
from typing import Optional


class LandmarkPreprocessor:
    """
    Preprocesses raw hand landmarks for model input.
    Applies normalization and augmentation techniques.
    """

    def __init__(self, sequence_length: int = 30):
        """
        Args:
            sequence_length: Number of frames for LSTM sequence input
        """
        self.sequence_length = sequence_length
        self.sequence_buffer = []

    def normalize(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks relative to wrist position.
        Makes detection translation-invariant.

        Args:
            landmarks: Raw array of shape (63,)

        Returns:
            Normalized array of shape (63,)
        """
        landmarks = landmarks.reshape(21, 3)

        # Use wrist (landmark 0) as origin
        wrist = landmarks[0].copy()
        landmarks -= wrist

        # Scale by hand size (wrist to middle finger tip distance)
        hand_size = np.linalg.norm(landmarks[12])
        if hand_size > 0:
            landmarks /= hand_size

        return landmarks.flatten()

    def add_to_sequence(self, landmarks: np.ndarray) -> Optional[np.ndarray]:
        """
        Add landmarks to rolling sequence buffer.

        Returns:
            Sequence array of shape (sequence_length, 63) when buffer is full,
            else None
        """
        normalized = self.normalize(landmarks)
        self.sequence_buffer.append(normalized)

        if len(self.sequence_buffer) > self.sequence_length:
            self.sequence_buffer.pop(0)

        if len(self.sequence_buffer) == self.sequence_length:
            return np.array(self.sequence_buffer)

        return None

    def reset_sequence(self):
        """Clear the sequence buffer."""
        self.sequence_buffer = []

    def augment(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply random augmentation for training data.
        Adds small noise for robustness.

        Args:
            landmarks: Normalized array of shape (63,)

        Returns:
            Augmented array
        """
        noise = np.random.normal(0, 0.01, landmarks.shape)
        return landmarks + noise

    def landmarks_to_single_frame(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Prepare single-frame input for CNN (non-sequence) model.

        Returns:
            Array of shape (1, 63)
        """
        normalized = self.normalize(landmarks)
        return normalized.reshape(1, -1)
