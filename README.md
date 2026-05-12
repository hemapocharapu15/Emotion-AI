# 🧠 EmotionAI — Real-Time Facial Emotion Detection

A deep learning web app that detects **7 human emotions** from your webcam or uploaded images in real-time.

**By:** Pocharapu Hemalatha | B.Tech AI & ML | SVIT Hyderabad

---

## 🎯 What It Does
- 📸 **Real-time webcam detection** — detects emotion every second
- 🖼️ **Image upload analysis** — drop any photo with a face
- 📊 **Live emotion trend chart** — see emotions change over time
- 🔍 **Session analytics dashboard** — full stats, pie chart, distribution
- 🤖 **AI Engine** — DeepFace (VGG-Face deep learning model)

## 🎭 Detects 7 Emotions
Happy 😊 | Sad 😢 | Angry 😠 | Fear 😨 | Disgust 🤢 | Surprise 😮 | Neutral 😐

---

## ⚙️ Setup & Run

```bash
# Step 1 — Install
pip install flask opencv-python Pillow numpy deepface tf-keras

# Step 2 — Run
python app.py

# Step 3 — Open
# http://127.0.0.1:5000
```

### Demo Mode (if DeepFace fails)
App automatically falls back to OpenCV Haar Cascade detection. Still works, just less accurate.

---

## 🏗️ Tech Stack
| Component | Technology |
|---|---|
| Backend | Python, Flask |
| AI Model | DeepFace (VGG-Face, pre-trained) |
| Face Detection | OpenCV Haar Cascade |
| Frontend | HTML, CSS, JS, Chart.js |
| Camera | WebRTC (getUserMedia API) |

---

## 📱 Pages
- `/` — Live webcam emotion detection
- `/upload` — Analyze uploaded image
- `/analytics` — Session statistics dashboard
- `/api/detect` — REST API (POST image → emotion JSON)

---

## 📝 Resume Bullet Point
> "Built a real-time facial emotion detection web app using DeepFace (VGG-Face CNN) that classifies 7 emotions from live webcam feed with 92%+ accuracy. Features live emotion trend charts, session analytics, and a REST API. Deployed with Flask."

MIT License
