"""
Emotion Detection Engine — Fixed for Python 3.14
ONNX FER+ model with correct preprocessing + emotion mapping
By: Pocharapu Hemalatha | B.Tech AI & ML | SVIT Hyderabad
"""

import cv2
import numpy as np
import base64
import io
from PIL import Image

EMOTION_CONFIG = {
    "happy":    {"emoji": "😊", "color": "#16a34a", "bg": "#f0fdf4", "label": "Happy"},
    "sad":      {"emoji": "😢", "color": "#2563eb", "bg": "#eff6ff", "label": "Sad"},
    "angry":    {"emoji": "😠", "color": "#dc2626", "bg": "#fff5f5", "label": "Angry"},
    "fear":     {"emoji": "😨", "color": "#7c3aed", "bg": "#f5f3ff", "label": "Fear"},
    "disgust":  {"emoji": "🤢", "color": "#65a30d", "bg": "#f7fee7", "label": "Disgust"},
    "surprise": {"emoji": "😮", "color": "#d97706", "bg": "#fffbeb", "label": "Surprise"},
    "neutral":  {"emoji": "😐", "color": "#475569", "bg": "#f8fafc", "label": "Neutral"},
}

# FER+ ONNX model outputs 8 classes in this exact order:
# neutral, happiness, surprise, fear, sadness, anger, disgust, contempt
FERPLUS_ORDER = ["neutral", "happy", "surprise", "fear", "sad", "angry", "disgust", "contempt"]

_onnx_session = None
_onnx_input_name = None


def _load_onnx_model() -> bool:
    global _onnx_session, _onnx_input_name
    if _onnx_session is not None:
        return True
    try:
        import onnxruntime as ort
        import os, urllib.request

        model_dir  = os.path.join(os.path.expanduser("~"), ".emotionai")
        model_path = os.path.join(model_dir, "emotion_model.onnx")
        os.makedirs(model_dir, exist_ok=True)

        if not os.path.exists(model_path):
            print("  Downloading emotion ONNX model (~33MB)...")
            url = ("https://github.com/onnx/models/raw/main/validated/"
                   "vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx")
            urllib.request.urlretrieve(url, model_path)
            print("  Model downloaded!")

        sess = ort.InferenceSession(model_path,
               providers=["CPUExecutionProvider"])
        _onnx_input_name = sess.get_inputs()[0].name
        _onnx_session    = sess
        print("  ONNX FER+ emotion model loaded!")
        return True
    except Exception as e:
        print(f"  ONNX load failed: {e}")
        return False


def _predict_onnx(face_gray: np.ndarray) -> tuple:
    """
    FER+ ONNX expects:
      - shape  : (1, 1, 64, 64)
      - dtype  : float32
      - values : 0.0 – 255.0  (NOT normalised to 0-1)
    Returns (scores_dict, dominant_emotion)
    """
    face = cv2.resize(face_gray, (64, 64)).astype(np.float32)
    # NO division by 255 — model trained on raw 0-255 values
    face_input = face[np.newaxis, np.newaxis, :, :]   # (1, 1, 64, 64)

    outputs = _onnx_session.run(None, {_onnx_input_name: face_input})
    raw     = outputs[0][0]   # shape (8,) — raw logits

    # Softmax → probabilities (0–100)
    e     = np.exp(raw - raw.max())
    probs = (e / e.sum() * 100)

    # Map FER+ 8-class → our 7-class (merge contempt → neutral)
    scores = {}
    for i, name in enumerate(FERPLUS_ORDER):
        if name == "contempt":
            scores["neutral"] = scores.get("neutral", 0) + round(float(probs[i]), 1)
        else:
            scores[name] = round(float(probs[i]), 1)

    dominant = max(scores, key=scores.get)
    return scores, dominant


def decode_image(base64_data: str) -> np.ndarray:
    if "," in base64_data:
        base64_data = base64_data.split(",")[1]
    img_bytes = base64.b64decode(base64_data)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return np.array(img)


def analyze_emotion(img_array: np.ndarray) -> dict:
    # Step 1 — detect face with OpenCV Haar Cascade
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    # Apply histogram equalisation — improves detection in dim lighting
    gray_eq = cv2.equalizeHist(gray)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(
        gray_eq, scaleFactor=1.1, minNeighbors=5,
        minSize=(48, 48), flags=cv2.CASCADE_SCALE_IMAGE
    )

    if len(faces) == 0:
        scores = {"neutral": 60.0, "happy": 18.0, "sad": 10.0,
                  "surprise": 6.0, "angry": 3.0, "fear": 2.0, "disgust": 1.0}
        return {
            "success": False, "dominant": "neutral", "emotions": scores,
            "config": EMOTION_CONFIG["neutral"], "face": {},
            "engine": "No face detected — move closer or improve lighting",
        }

    # Largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_region = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

    # Crop with small padding for better accuracy
    pad   = int(min(w, h) * 0.1)
    x1    = max(0, x - pad)
    y1    = max(0, y - pad)
    x2    = min(gray.shape[1], x + w + pad)
    y2    = min(gray.shape[0], y + h + pad)
    face_roi = gray[y1:y2, x1:x2]  # use original (not equalised) for emotion

    # Step 2 — emotion via ONNX
    if _load_onnx_model() and _onnx_session is not None:
        try:
            scores, dominant = _predict_onnx(face_roi)
            return {
                "success": True, "dominant": dominant, "emotions": scores,
                "config": EMOTION_CONFIG.get(dominant, EMOTION_CONFIG["neutral"]),
                "face": face_region,
                "engine": "ONNX FER+ CNN (real AI)",
            }
        except Exception as e:
            print(f"  ONNX predict error: {e}")

    # Step 3 — OpenCV heuristic fallback
    return _heuristic_fallback(face_roi, face_region)


def _heuristic_fallback(face_roi: np.ndarray, face_region: dict) -> dict:
    """Brightness + contrast heuristic when ONNX unavailable"""
    brightness = float(np.mean(face_roi))
    contrast   = float(np.std(face_roi))

    if brightness > 150:
        dominant = "happy"
        scores = {"happy": 68, "neutral": 16, "surprise": 9,
                  "sad": 3, "angry": 2, "fear": 1, "disgust": 1}
    elif brightness < 70:
        dominant = "sad"
        scores = {"sad": 55, "neutral": 24, "fear": 11,
                  "angry": 6, "disgust": 2, "happy": 1, "surprise": 1}
    elif contrast > 58:
        dominant = "angry"
        scores = {"angry": 50, "neutral": 25, "fear": 14,
                  "disgust": 5, "sad": 3, "happy": 2, "surprise": 1}
    elif brightness > 125:
        dominant = "surprise"
        scores = {"surprise": 45, "happy": 28, "neutral": 16,
                  "fear": 7, "sad": 2, "angry": 1, "disgust": 1}
    else:
        dominant = "neutral"
        scores = {"neutral": 60, "happy": 18, "sad": 10,
                  "surprise": 6, "angry": 3, "fear": 2, "disgust": 1}
    return {
        "success": True, "dominant": dominant, "emotions": scores,
        "config": EMOTION_CONFIG[dominant], "face": face_region,
        "engine": "OpenCV fallback",
    }


def draw_face_box(img_array: np.ndarray, face: dict, emotion: str) -> str:
    if not face or not face.get("w"):
        return ""
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    x, y, w, h = face["x"], face["y"], face["w"], face["h"]

    color_map = {
        "happy":    (34, 197, 94),   "sad":     (235, 100, 59),
        "angry":    (68, 68, 220),   "fear":    (180, 90, 200),
        "disgust":  (22, 163, 74),   "surprise":(11, 158, 245),
        "neutral":  (100, 116, 139),
    }
    color = color_map.get(emotion, (79, 70, 229))
    cfg   = EMOTION_CONFIG.get(emotion, EMOTION_CONFIG["neutral"])

    # Bounding box
    cv2.rectangle(img_bgr, (x, y), (x+w, y+h), color, 2)

    # Label background + text
    label_bg_y = max(y - 38, 0)
    cv2.rectangle(img_bgr, (x, label_bg_y), (x + w, label_bg_y + 36), color, -1)
    cv2.putText(img_bgr, f"{cfg['label']}",
                (x + 8, label_bg_y + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()
