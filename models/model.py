"""
model.py
--------
Sign language model using scikit-learn RandomForest.
No TensorFlow needed.
"""

import numpy as np
import os
import pickle
from typing import Tuple, Optional


class SignLanguageModel:

    LABELS = [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
        "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
        "U", "V", "W", "X", "Y", "Z",
        "HELLO", "THANK_YOU", "YES", "NO", "PLEASE"
    ]

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_type: str = "cnn",
        confidence_threshold: float = 0.3
    ):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.model_path = model_path or "models/asl_model.pkl"
        self._load_or_default()

    def _load_or_default(self):
        pkl_path = self.model_path.replace(".h5", ".pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                self.model = pickle.load(f)
            print(f"[Model] Loaded from {pkl_path}")
        else:
            print("[Model] No saved model found. Run: python models/train.py")

    def predict(self, landmarks: np.ndarray) -> Tuple[str, float]:
        if self.model is None:
            return "?", 0.0

        if landmarks.ndim > 1:
            landmarks = landmarks.flatten()

        landmarks = landmarks.reshape(1, -1)
        proba = self.model.predict_proba(landmarks)[0]
        confidence = float(np.max(proba))
        class_idx = int(np.argmax(proba))

        label = self.model.classes_[class_idx]
        return label, confidence

    def save(self, path: str):
        if self.model:
            with open(path, "wb") as f:
                pickle.dump(self.model, f)
            print(f"[Model] Saved to {path}")