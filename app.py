"""
app.py
------
Main Flask application for Sign Language Recognition.
Provides REST API endpoints and serves the web UI.

Run: python app.py
"""

import os
import sys
import cv2
import numpy as np
import base64
import json
from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.dirname(__file__))
from utils.hand_detector import HandDetector
from utils.preprocessor import LandmarkPreprocessor
from utils.llm_handler import LLMHandler
from models.model import SignLanguageModel

# ─────────────────────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev_secret_key_change_in_production")
CORS(app)

# ─────────────────────────────────────────────────────────────
# Initialize Models and Utilities
# ─────────────────────────────────────────────────────────────
print("[App] Initializing components...")

detector = HandDetector(
    static_image_mode=True,
    min_detection_confidence=0.7
)

preprocessor = LandmarkPreprocessor()

sign_model = SignLanguageModel(
    model_path="models/asl_model.pkl",
    model_type="cnn",
    confidence_threshold=0.75
)

llm = LLMHandler(provider="gemini")

# Session state (in-memory for demo; use Redis for production)
session_state = {
    "detected_signs": [],
    "current_sentence": ""
}

print("[App] All components initialized.")


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main web interface."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": sign_model.model is not None,
        "llm_available": llm.is_available(),
        "version": "1.0.0"
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict sign language from a base64-encoded image frame.

    Request body:
        { "image": "<base64_string>" }

    Response:
        {
            "sign": "A",
            "confidence": 0.92,
            "landmarks_detected": true
        }
    """
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "No image provided"}), 400

        # Decode base64 image
        image_data = data["image"]
        if "," in image_data:
            image_data = image_data.split(",")[1]

        img_bytes = base64.b64decode(image_data)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        # Detect landmarks
        _, landmarks = detector.detect(frame)

        if landmarks is None:
            return jsonify({
                "sign": None,
                "confidence": 0.0,
                "landmarks_detected": False,
                "message": "No hand detected"
            })

        # Extract and preprocess
        lm_array = detector.extract_landmarks(landmarks)
        processed = preprocessor.landmarks_to_single_frame(lm_array)

        # Predict
        sign, confidence = sign_model.predict(processed)

        # Add to session
        if sign != "?" and confidence > 0.3:
            session_state["detected_signs"].append(sign)
            # Keep last 20 detections
            if len(session_state["detected_signs"]) > 20:
                session_state["detected_signs"] = session_state["detected_signs"][-20:]

        return jsonify({
            "sign": sign,
            "confidence": round(confidence, 4),
            "landmarks_detected": True,
            "detected_sequence": session_state["detected_signs"]
        })

    except Exception as e:
        print(f"[Predict] Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/translate", methods=["POST"])
def translate():
    """
    Use LLM to construct sentence from detected signs.

    Request body:
        { "signs": ["H", "E", "L", "L", "O"] }
        or {} to use session signs

    Response:
        { "sentence": "Hello" }
    """
    try:
        data = request.get_json() or {}
        signs = data.get("signs", session_state["detected_signs"])

        if not signs:
            return jsonify({"sentence": "", "message": "No signs to translate"})

        sentence = llm.build_sentence(signs)
        session_state["current_sentence"] = sentence

        return jsonify({
            "sentence": sentence,
            "signs_used": signs,
            "llm_available": llm.is_available()
        })

    except Exception as e:
        print(f"[Translate] Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/clear", methods=["POST"])
def clear_session():
    """Clear the current detection session."""
    session_state["detected_signs"] = []
    session_state["current_sentence"] = ""
    return jsonify({"status": "cleared"})


@app.route("/session", methods=["GET"])
def get_session():
    """Get current session state."""
    return jsonify(session_state)


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=os.getenv("FLASK_DEBUG", "1") == "1"
    )
