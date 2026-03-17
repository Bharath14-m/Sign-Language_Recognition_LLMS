/**
 * main.js
 * -------
 * Frontend logic for Sign Language Recognition app.
 * Handles webcam capture, API calls, and UI updates.
 */

// ─── State ───────────────────────────────────────────────────
const state = {
  stream: null,
  isCapturing: false,
  captureInterval: null,
  detectedSigns: [],
  lastSign: null,
  signHoldCount: 0,
  HOLD_THRESHOLD: 3, // frames to confirm a sign
  CAPTURE_FPS: 10, // frames per second to send to API
};

const ALPHABETS = [
  "A",
  "B",
  "C",
  "D",
  "E",
  "F",
  "G",
  "H",
  "I",
  "J",
  "K",
  "L",
  "M",
  "N",
  "O",
  "P",
  "Q",
  "R",
  "S",
  "T",
  "U",
  "V",
  "W",
  "X",
  "Y",
  "Z",
];

// ─── Init ─────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  buildAlphabetGrid();
  checkHealth();
});

// ─── Health Check ────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const dot = document.getElementById("statusDot");
    const txt = document.getElementById("statusText");

    if (data.status === "ok") {
      dot.classList.add("online");
      const llmStatus = data.llm_available ? "LLM Ready" : "LLM Offline";
      txt.textContent = `Server Online | ${llmStatus}`;
    }
  } catch {
    document.getElementById("statusDot").classList.add("offline");
    document.getElementById("statusText").textContent = "Server Offline";
  }
}

// ─── Camera ──────────────────────────────────────────────────
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
    });

    state.stream = stream;
    const video = document.getElementById("video");
    video.srcObject = stream;

    document.getElementById("cameraOverlay").style.display = "none";
    document.getElementById("startBtn").disabled = true;
    document.getElementById("stopBtn").disabled = false;
    document.getElementById("predictionBadge").style.display = "block";

    // Start sending frames
    state.isCapturing = true;
    state.captureInterval = setInterval(
      captureAndPredict,
      1000 / state.CAPTURE_FPS,
    );
  } catch (err) {
    alert("Camera access denied or unavailable: " + err.message);
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }

  state.isCapturing = false;
  clearInterval(state.captureInterval);

  document.getElementById("video").srcObject = null;
  document.getElementById("cameraOverlay").style.display = "flex";
  document.getElementById("startBtn").disabled = false;
  document.getElementById("stopBtn").disabled = true;
  document.getElementById("predictionBadge").style.display = "none";

  updateCurrentSign("–", 0);
}

// ─── Capture & Predict ───────────────────────────────────────
function captureAndPredict() {
  if (!state.isCapturing) return;

  const video = document.getElementById("video");
  const canvas = document.getElementById("canvas");

  if (video.readyState !== 4) return;

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0);

  const imageData = canvas.toDataURL("image/jpeg", 0.7);

  fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: imageData }),
  })
    .then((res) => res.json())
    .then((data) => handlePrediction(data))
    .catch((err) => console.warn("[Predict] Error:", err));
}

function handlePrediction(data) {
  if (!data.landmarks_detected) {
    updateCurrentSign("–", 0);
    return;
  }

  const { sign, confidence } = data;
  updateCurrentSign(sign, confidence);

  // Badge update
  document.getElementById("predLetter").textContent = sign || "?";
  document.getElementById("predConf").textContent = confidence
    ? (confidence * 100).toFixed(0) + "%"
    : "";

  // Debounce: only add if sign held for threshold frames
  if (sign && sign !== "?" && sign === state.lastSign) {
    state.signHoldCount++;
    if (state.signHoldCount === state.HOLD_THRESHOLD) {
      addSignToSequence(sign);
    }
  } else {
    state.lastSign = sign;
    state.signHoldCount = 0;
  }

  // Highlight alphabet grid
  highlightAlpha(sign);
}

// ─── Current Sign Display ────────────────────────────────────
function updateCurrentSign(sign, confidence) {
  document.getElementById("currentSign").textContent = sign || "–";
  const pct = Math.round((confidence || 0) * 100);
  document.getElementById("confidenceBar").style.width = pct + "%";
  document.getElementById("confidenceLabel").textContent =
    confidence > 0 ? `Confidence: ${pct}%` : "Confidence: –";
}

// ─── Sequence ────────────────────────────────────────────────
function addSignToSequence(sign) {
  state.detectedSigns.push(sign);

  const box = document.getElementById("sequenceBox");
  // Remove placeholder
  const placeholder = box.querySelector(".placeholder-text");
  if (placeholder) placeholder.remove();

  const chip = document.createElement("span");
  chip.className = "sign-chip";
  chip.textContent = sign;
  box.appendChild(chip);
  box.scrollLeft = box.scrollWidth;
}

function highlightAlpha(sign) {
  document.querySelectorAll(".alpha-chip").forEach((el) => {
    el.classList.toggle("active", el.textContent === sign);
  });
}

// ─── LLM Sentence Builder ────────────────────────────────────
async function buildSentence() {
  if (state.detectedSigns.length === 0) {
    setLlmStatus("No signs detected yet.", "error");
    return;
  }

  setLlmStatus("Building sentence with AI...", "loading");
  document.getElementById("sentenceBox").innerHTML =
    '<span class="placeholder-text">Thinking...</span>';

  try {
    const res = await fetch("/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ signs: state.detectedSigns }),
    });

    const data = await res.json();

    if (data.sentence) {
      document.getElementById("sentenceBox").textContent = data.sentence;
      setLlmStatus("✅ Sentence built successfully", "success");
    } else {
      setLlmStatus("Could not build sentence.", "error");
    }
  } catch (err) {
    setLlmStatus("Error: " + err.message, "error");
  }
}

function setLlmStatus(msg, type) {
  const el = document.getElementById("llmStatus");
  el.textContent = msg;
  el.className = "llm-status " + (type || "");
}

// ─── Speech ──────────────────────────────────────────────────
function speakSentence() {
  const text = document.getElementById("sentenceBox").textContent;
  if (!text || text.includes("Press") || text.includes("Thinking")) return;

  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 0.9;
  utterance.pitch = 1.0;
  speechSynthesis.speak(utterance);
}

// ─── Copy ────────────────────────────────────────────────────
function copySentence() {
  const text = document.getElementById("sentenceBox").textContent;
  if (!text || text.includes("Press")) return;
  navigator.clipboard.writeText(text).then(() => {
    setLlmStatus("📋 Copied to clipboard!", "success");
  });
}

// ─── Clear ───────────────────────────────────────────────────
async function clearSession() {
  state.detectedSigns = [];
  state.lastSign = null;
  state.signHoldCount = 0;

  document.getElementById("sequenceBox").innerHTML =
    '<span class="placeholder-text">Signs will appear here...</span>';
  document.getElementById("sentenceBox").innerHTML =
    '<span class="placeholder-text">Press "Build Sentence" to translate...</span>';
  document.getElementById("llmStatus").textContent = "";
  updateCurrentSign("–", 0);

  document
    .querySelectorAll(".alpha-chip")
    .forEach((el) => el.classList.remove("active"));

  await fetch("/clear", { method: "POST" });
}

// ─── Alphabet Grid ───────────────────────────────────────────
function buildAlphabetGrid() {
  const grid = document.getElementById("alphabetGrid");
  ALPHABETS.forEach((letter) => {
    const chip = document.createElement("div");
    chip.className = "alpha-chip";
    chip.textContent = letter;
    chip.title = `ASL: ${letter}`;
    chip.onclick = () => addSignToSequence(letter);
    grid.appendChild(chip);
  });

  // Add common words
  ["HELLO", "YES", "NO", "PLEASE", "THANK YOU"].forEach((word) => {
    const chip = document.createElement("div");
    chip.className = "alpha-chip";
    chip.style.gridColumn = "span 2";
    chip.textContent = word;
    chip.onclick = () => addSignToSequence(word);
    grid.appendChild(chip);
  });
}
