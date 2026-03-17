"""
train.py
--------
Trains sign language model using scikit-learn RandomForest.
No TensorFlow needed — works on all platforms.

Usage:
    python models/train.py
"""

import os
import sys
import numpy as np
import json
import pickle
import argparse

sys.path.append(os.path.dirname(os.path.dirname(__file__)))


def load_dataset(data_dir: str = "data"):
    X, y = [], []

    if not os.path.exists(data_dir):
        print(f"[Train] Data directory '{data_dir}' not found.")
        sys.exit(1)

    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    if not classes:
        print("[Train] No class folders found.")
        sys.exit(1)

    print(f"[Train] Found {len(classes)} classes: {classes}")

    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        files = [f for f in os.listdir(cls_dir) if f.endswith(".npy")]
        for f in files:
            arr = np.load(os.path.join(cls_dir, f))
            X.append(arr)
            y.append(cls)

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    print(f"[Train] Total samples: {len(X)}, Shape: {X.shape}")
    return X, y, classes


def train():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    import matplotlib.pyplot as plt

    X, y, classes = load_dataset("data")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"[Train] Train: {len(X_train)}, Test: {len(X_test)}")
    print("[Train] Training RandomForest model...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n[Train] Test Accuracy: {accuracy:.4f}")
    print("\n[Train] Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    os.makedirs("models", exist_ok=True)
    model_path = "models/asl_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Train] Model saved to {model_path}")

    # Save labels
    with open("data/labels.json", "w") as f:
        json.dump({"classes": classes}, f, indent=2)
    print("[Train] Labels saved to data/labels.json")

    # Feature importance plot
    plt.figure(figsize=(12, 4))
    plt.bar(range(len(model.feature_importances_)),
            model.feature_importances_, color="#6c63ff")
    plt.title("Feature Importance (Landmark Dimensions)")
    plt.xlabel("Feature Index")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig("models/feature_importance.png")
    print("[Train] Plot saved to models/feature_importance.png")


if __name__ == "__main__":
    train()