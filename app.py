"""
EmotionAI — Real-Time Face Emotion Detection
By: Pocharapu Hemalatha | B.Tech AI & ML | SVIT Hyderabad

Features:
  - Real-time webcam emotion detection
  - 7 emotion classes (Happy, Sad, Angry, Fear, Disgust, Surprise, Neutral)
  - Live emotion trend chart
  - Session analytics dashboard
  - Image upload analysis
  - REST API for emotion detection
"""

from flask import Flask, render_template, request, jsonify, session
from detector import decode_image, analyze_emotion, draw_face_box, EMOTION_CONFIG
from analytics import EmotionTracker
import uuid, json, base64, os
from PIL import Image
import io

app = Flask(__name__)
app.secret_key = "emotionai-hema-svit-2025-xK9"

# Per-session trackers
trackers = {}

def get_tracker() -> EmotionTracker:
    sid = session.get("sid")
    if not sid or sid not in trackers:
        sid = str(uuid.uuid4())[:8]
        session["sid"] = sid
        trackers[sid] = EmotionTracker()
    return trackers[sid]


# ── Pages ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", emotions=EMOTION_CONFIG)

@app.route("/upload")
def upload_page():
    return render_template("upload.html", emotions=EMOTION_CONFIG)

@app.route("/analytics")
def analytics_page():
    tracker = get_tracker()
    stats   = tracker.get_stats()
    chart   = tracker.get_chart_data()
    return render_template("analytics.html", stats=stats, chart=chart, emotions=EMOTION_CONFIG)


# ── API ──────────────────────────────────────────────────────────────────────
@app.route("/api/detect", methods=["POST"])
def detect():
    """Main detection endpoint — called every second from webcam"""
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    try:
        img_array = decode_image(data["image"])
        result    = analyze_emotion(img_array)
        annotated = draw_face_box(img_array, result.get("face", {}), result["dominant"])

        # Track in session analytics
        tracker = get_tracker()
        tracker.record(result["dominant"], result["emotions"])

        return jsonify({
            "dominant":   result["dominant"],
            "emotions":   result["emotions"],
            "config":     result["config"],
            "annotated":  annotated,
            "engine":     result.get("engine", ""),
            "stats":      tracker.get_stats(),
            "chart":      tracker.get_chart_data(),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload-analyze", methods=["POST"])
def upload_analyze():
    """Analyze uploaded image file"""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
        import numpy as np
        img_array = np.array(img)
        result    = analyze_emotion(img_array)
        annotated = draw_face_box(img_array, result.get("face", {}), result["dominant"])

        tracker = get_tracker()
        tracker.record(result["dominant"], result["emotions"])

        return jsonify({
            "dominant":  result["dominant"],
            "emotions":  result["emotions"],
            "config":    result["config"],
            "annotated": annotated,
            "engine":    result.get("engine", ""),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats")
def api_stats():
    tracker = get_tracker()
    return jsonify(tracker.get_stats())


@app.route("/api/reset", methods=["POST"])
def api_reset():
    tracker = get_tracker()
    tracker.reset()
    return jsonify({"status": "reset"})


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  🧠  EmotionAI — Real-Time Emotion Detection")
    print("  🌐  http://127.0.0.1:5000")
    print("="*55)
    print("\n  Trying to import DeepFace...")
    try:
        from deepface import DeepFace
        print("  ✅ DeepFace ready — Full AI mode active!")
    except ImportError:
        print("  ⚠  DeepFace not installed — OpenCV demo mode")
        print("  👉 For full AI: pip install deepface")
    print("="*55 + "\n")
    app.run(debug=True)
