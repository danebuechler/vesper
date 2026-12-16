"""Hand tracking with the MediaPipe Tasks HandLandmarker (VIDEO running mode).

mediapipe 1.x no longer ships the legacy mp.solutions.hands API, so this uses the
Tasks API, which needs the hand_landmarker.task model file (see README).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("vesper.tracker")

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
    (17, 18), (18, 19), (19, 20),
]


class TrackerError(RuntimeError):
    pass


@dataclass(frozen=True)
class HandResult:
    landmarks: np.ndarray  # (21, 3) normalised x, y (image coords) and relative z
    score: float           # handedness classification score; the Tasks API's per-hand confidence
    handedness: str        # "Left" / "Right" as MediaPipe sees the (unmirrored) image


class HandTracker:
    def __init__(self, model_path: str | Path, min_detection_confidence=0.6,
                 min_presence_confidence=0.5, min_tracking_confidence=0.5, num_hands: int = 1):
        path = Path(model_path)
        if not path.is_file():
            raise TrackerError(
                f"hand model not found at {path}. Download it with:\n"
                f"  mkdir -p {path.parent} && curl -L -o {path} {MODEL_URL}")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ms = -1

    def process(self, frame_bgr: np.ndarray, t: float) -> HandResult | None:
        """The most confident hand, or None."""
        hands = self.process_all(frame_bgr, t)
        return hands[0] if hands else None

    def process_all(self, frame_bgr: np.ndarray, t: float) -> list[HandResult]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(int(t * 1000), self._last_ms + 1)  # VIDEO mode needs strictly increasing stamps
        self._last_ms = ts_ms
        res = self._lm.detect_for_video(image, ts_ms)
        out = []
        for i, hand in enumerate(res.hand_landmarks or []):
            lms = np.array([[p.x, p.y, p.z] for p in hand], dtype=float)
            cat = res.handedness[i][0] if i < len(res.handedness) and res.handedness[i] else None
            out.append(HandResult(lms, float(cat.score) if cat else float("nan"),
                                  cat.category_name if cat else "?"))
        out.sort(key=lambda h: -h.score if h.score == h.score else 0.0)
        return out

    def close(self) -> None:
        self._lm.close()


def draw_hand(img: np.ndarray, landmarks: np.ndarray, color=(0, 255, 0)) -> None:
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, *_ in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 2)
    for i, p in enumerate(pts):
        cv2.circle(img, p, 6 if i in (4, 8, 12) else 3, (0, 0, 255) if i == 8 else (255, 255, 255), -1)
