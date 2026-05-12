"""
Emotion Analytics Tracker
Tracks session emotion history, trends, and insights
"""
from collections import defaultdict, deque
from datetime import datetime
import time

class EmotionTracker:
    def __init__(self, max_history=100):
        self.history   = deque(maxlen=max_history)
        self.counts    = defaultdict(int)
        self.start_time = time.time()
        self.total_analyses = 0

    def record(self, emotion: str, scores: dict):
        ts = datetime.now().strftime("%H:%M:%S")
        self.history.append({
            "emotion":   emotion,
            "scores":    scores,
            "timestamp": ts,
            "time":      time.time(),
        })
        self.counts[emotion] += 1
        self.total_analyses  += 1

    def get_dominant_overall(self) -> str:
        if not self.counts:
            return "neutral"
        return max(self.counts, key=self.counts.get)

    def get_percentage(self, emotion: str) -> float:
        if self.total_analyses == 0:
            return 0.0
        return round((self.counts[emotion] / self.total_analyses) * 100, 1)

    def get_mood_trend(self) -> str:
        if len(self.history) < 5:
            return "Analyzing..."
        recent = [h["emotion"] for h in list(self.history)[-10:]]
        positive = sum(1 for e in recent if e in ["happy", "surprise"])
        negative = sum(1 for e in recent if e in ["sad", "angry", "fear", "disgust"])
        if positive > negative:
            return "😊 Positive Trend"
        elif negative > positive:
            return "😟 Needs a break"
        return "😐 Balanced"

    def get_session_duration(self) -> str:
        secs = int(time.time() - self.start_time)
        m, s = divmod(secs, 60)
        return f"{m}m {s}s"

    def get_stats(self) -> dict:
        return {
            "total":       self.total_analyses,
            "counts":      dict(self.counts),
            "dominant":    self.get_dominant_overall(),
            "trend":       self.get_mood_trend(),
            "duration":    self.get_session_duration(),
            "percentages": {e: self.get_percentage(e) for e in self.counts},
        }

    def get_chart_data(self) -> dict:
        """Last 20 detections for live chart"""
        recent = list(self.history)[-20:]
        return {
            "labels":  [h["timestamp"] for h in recent],
            "happy":   [h["scores"].get("happy", 0) for h in recent],
            "sad":     [h["scores"].get("sad", 0) for h in recent],
            "angry":   [h["scores"].get("angry", 0) for h in recent],
            "neutral": [h["scores"].get("neutral", 0) for h in recent],
        }

    def reset(self):
        self.history.clear()
        self.counts.clear()
        self.total_analyses = 0
        self.start_time = time.time()
