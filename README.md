# Sign Language Recognition using LLMs

A full-stack AI system that recognizes American Sign Language (ASL) hand gestures in real-time using MediaPipe for landmark extraction and an LLM (Google Gemini / OpenAI GPT) for natural language translation and sentence construction.

---

## Project Architecture

```
User Webcam
     │
     ▼
MediaPipe Hands  ──►  Hand Landmarks (21 keypoints x 3D)
     │
     ▼
CNN / LSTM Model  ──►  Predicted Sign Letter / Word
     │
     ▼
LLM (Gemini/GPT)  ──►  Sentence Construction + Context
     │
     ▼
Flask Web App  ──►  Real-time UI with Speech Output
```

---

## Features

- Real-time hand landmark detection using MediaPipe
- ASL alphabet (A-Z) and common word recognition
- LLM-powered sentence construction from detected signs
- Text-to-speech output
- REST API endpoints
- Interactive web UI with live webcam feed
- Dataset collection utility
- Model training pipeline

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Hand Detection | MediaPipe |
| ML Model | CNN + LSTM (TensorFlow/Keras) |
| LLM Integration | Google Gemini API / OpenAI GPT |
| Backend | Flask (Python) |
| Frontend | HTML, CSS, JavaScript |
| Data Processing | NumPy, OpenCV, Pandas |

---

## Setup Instructions

### 1. Clone / Extract the project
```bash
cd sign_language_llm
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up API Key
Create a `.env` file in the root directory:
```
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here   # optional
SECRET_KEY=your_flask_secret_key
```

Get Gemini API key free at: https://makersuite.google.com/app/apikey

### 5. Collect training data (optional - dataset included)
```bash
python utils/collect_data.py
```

### 6. Train the model (optional - pretrained weights included structure)
```bash
python models/train.py
```

### 7. Run the application
```bash
python app.py
```

Open browser at: **http://localhost:5000**

---

## Project Structure

```
sign_language_llm/
├── app.py                      # Main Flask application
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
├── README.md
├── data/
│   ├── collect_data.py         # Data collection script
│   └── labels.json             # ASL class labels
├── models/
│   ├── train.py                # Model training script
│   ├── model.py                # CNN+LSTM architecture
│   └── asl_model.h5            # (generated after training)
├── utils/
│   ├── hand_detector.py        # MediaPipe wrapper
│   ├── preprocessor.py         # Landmark preprocessing
│   └── llm_handler.py          # LLM API integration
├── static/
│   ├── css/style.css
│   └── js/main.js
├── templates/
│   └── index.html
└── notebooks/
    └── exploration.ipynb       # EDA and model exploration
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main web interface |
| POST | `/predict` | Predict sign from image frame |
| POST | `/translate` | LLM sentence construction |
| GET | `/health` | Health check |

---

## Model Performance

| Metric | Value |
|--------|-------|
| Architecture | CNN + LSTM |
| Input | 63 landmarks (21 x 3) |
| Classes | 26 (A-Z) + 5 common words |
| Expected Accuracy | ~92-96% (after full training) |

---

## How to Use

1. Open the web app in browser
2. Allow webcam access
3. Show ASL hand signs to the camera
4. Detected letters appear on screen
5. Click **"Build Sentence"** to use LLM to construct a meaningful sentence
6. Click **"Speak"** for text-to-speech output

---

## Resume / Academic Notes

This project demonstrates:
- End-to-end ML pipeline (SDLC)
- Deep Learning (CNN + LSTM)
- LLM API integration
- REST API development (Flask)
- Real-time computer vision (OpenCV, MediaPipe)
- Full-stack development (HTML/CSS/JS + Python backend)
- OOP and modular software architecture
