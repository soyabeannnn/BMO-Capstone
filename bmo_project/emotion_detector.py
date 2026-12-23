"""Face detection -> FER classification -> smoothing -> StateManager.

Runs in its own thread at ~5 FPS. Design notes for the report:
- MediaPipe face detection (min confidence 0.5), largest face wins. Newer
  MediaPipe wheels dropped the legacy ``solutions`` API, so OpenCV's Haar
  cascade is a built-in fallback that needs no model download.
- The classifier's input size/channels/dtype are READ FROM THE INTERPRETER, not
  hard-coded (48x48 gray FER2013 models and 96x96 RGB MobileNet-V2 both work).
  Labels and normalisation come from ``emotion_model.json`` written by
  training/train_fer.py, defaulting to FER2013 order.
- Predictions are smoothed with the mode of the last 5 to stop the face
  flickering between labels; no face for >5 s -> neutral (in StateManager).
- If the camera or model fails, the thread logs, marks camera_ok=False and
  keeps retrying; emotion simply stays neutral. It never crashes the app.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

import config

log = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]  # x, y, w, h in pixels


# --------------------------------------------------------------------------
# Smoothing (pure)
# --------------------------------------------------------------------------
class EmotionSmoother:
    """Rolling mode of the last N labels. Ties go to the most recent label."""

    def __init__(self, window: int = config.SMOOTHING_WINDOW):
        self.history: deque = deque(maxlen=window)

    def add(self, label: str) -> str:
        self.history.append(label)
        return self.current()

    def current(self) -> Optional[str]:
        if not self.history:
            return None
        counts = Counter(self.history)
        best = max(counts.values())
        for label in reversed(self.history):
            if counts[label] == best:
                return label
        return None  # unreachable

    def clear(self) -> None:
        self.history.clear()


# --------------------------------------------------------------------------
# Face detection
# --------------------------------------------------------------------------
_HAAR_FILE = "haarcascade_frontalface_default.xml"
# Debian/Raspberry Pi OS's apt OpenCV (python3-opencv) has no cv2.data; its
# cascades come from the opencv-data package in one of these folders.
_HAAR_SYSTEM_DIRS = ("/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades")


def _haar_path(cv2) -> Path:
    """Find OpenCV's frontal-face cascade for pip and apt builds alike."""
    data = getattr(cv2, "data", None)
    candidates = [Path(data.haarcascades)] if data is not None else []
    candidates += [Path(d) for d in _HAAR_SYSTEM_DIRS]
    for folder in candidates:
        if (folder / _HAAR_FILE).is_file():
            return folder / _HAAR_FILE
    raise FileNotFoundError(f"{_HAAR_FILE} not found (on the Pi: sudo apt install opencv-data)")


class FaceDetector:
    def __init__(self, min_confidence: float = config.FACE_MIN_CONFIDENCE):
        self.backend = None
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions"):
                self._mp = mp.solutions.face_detection.FaceDetection(
                    model_selection=0, min_detection_confidence=min_confidence)
                self.backend = "mediapipe"
        except Exception as exc:
            log.info("MediaPipe face detection unavailable (%s)", exc)
        if self.backend is None:
            import cv2
            self._haar = cv2.CascadeClassifier(str(_haar_path(cv2)))
            self.backend = "haar"
        log.info("face detector: %s", self.backend)

    def largest_face(self, bgr: np.ndarray) -> Optional[Box]:
        import cv2
        h, w = bgr.shape[:2]
        if self.backend == "mediapipe":
            res = self._mp.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if not res.detections:
                return None
            boxes = []
            for d in res.detections:
                bb = d.location_data.relative_bounding_box
                boxes.append((int(bb.xmin * w), int(bb.ymin * h),
                              int(bb.width * w), int(bb.height * h)))
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            boxes = [tuple(map(int, b)) for b in self._haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))]
        if not boxes:
            return None
        return max(boxes, key=lambda b: b[2] * b[3])

    def close(self) -> None:
        if self.backend == "mediapipe":
            self._mp.close()


def crop_face(frame: np.ndarray, box: Box, margin: float = config.FACE_MARGIN) -> np.ndarray:
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    return frame[y0:y1, x0:x1]


# --------------------------------------------------------------------------
# Classifier
# --------------------------------------------------------------------------
def _load_interpreter(path: Path):
    errors = []
    for mod, attr in (("ai_edge_litert.interpreter", "Interpreter"),
                      ("tflite_runtime.interpreter", "Interpreter"),
                      ("tensorflow.lite", "Interpreter")):
        try:
            module = __import__(mod, fromlist=[attr])
            return getattr(module, attr)(model_path=str(path), num_threads=2)
        except Exception as exc:  # try the next runtime
            errors.append(f"{mod}: {exc}")
    raise RuntimeError("no TFLite runtime available: " + "; ".join(errors))


class EmotionClassifier:
    def __init__(self, model_path: Path = config.EMOTION_MODEL_PATH,
                 meta_path: Path = config.EMOTION_MODEL_META):
        self.interp = _load_interpreter(model_path)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        _, self.h, self.w, self.c = self.inp["shape"]
        meta = {}
        if Path(meta_path).exists():
            meta = json.loads(Path(meta_path).read_text())
        self.labels: List[str] = meta.get("labels", config.FER_LABELS)
        self.norm: str = meta.get("normalisation", "0_1")  # "0_1" | "-1_1" | "0_255"
        # If the model was trained on 48x48 FER2013 upscaled to e.g. 96x96, go
        # through 48x48 first so live crops have the same blur as training data.
        self.source_size = meta.get("source_size")
        log.info("FER model %s input=%sx%sx%s %s norm=%s labels=%s", model_path.name,
                 self.h, self.w, self.c, self.inp["dtype"].__name__, self.norm, self.labels)

    def preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        import cv2
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)  # FER2013 is grayscale
        if self.source_size:
            s = int(self.source_size)
            gray = cv2.resize(gray, (s, s), interpolation=cv2.INTER_AREA)
        img = cv2.resize(gray, (int(self.w), int(self.h)), interpolation=cv2.INTER_LINEAR)
        x = img.astype(np.float32)
        if self.norm == "0_1":
            x /= 255.0
        elif self.norm == "-1_1":
            x = x / 127.5 - 1.0
        x = np.repeat(x[..., None], int(self.c), axis=-1)  # gray -> C channels
        x = x[None, ...]
        if self.inp["dtype"] in (np.int8, np.uint8):
            scale, zero = self.inp["quantization"]
            x = np.clip(np.round(x / scale + zero), np.iinfo(self.inp["dtype"]).min,
                        np.iinfo(self.inp["dtype"]).max)
        return x.astype(self.inp["dtype"])

    def _scores(self, face_bgr: np.ndarray) -> np.ndarray:
        self.interp.set_tensor(self.inp["index"], self.preprocess(face_bgr))
        self.interp.invoke()
        y = self.interp.get_tensor(self.out["index"])[0].astype(np.float32)
        if self.out["dtype"] in (np.int8, np.uint8):
            scale, zero = self.out["quantization"]
            y = (y - zero) * scale
        return y

    def predict(self, face_bgr: np.ndarray, mirror: bool = config.FER_MIRROR_AVERAGE
                ) -> Tuple[str, np.ndarray]:
        """Classify a face crop. With ``mirror`` the scores of the face and its
        left-right flip are averaged: on the FER2013 test split (3,589 images)
        this lifts accuracy from 65.7 % to 67.0 % (angry, sad and neutral each
        about +1.7 points) for one extra ~6 ms inference."""
        y = self._scores(face_bgr)
        if mirror:
            import cv2
            y = (y + self._scores(cv2.flip(face_bgr, 1))) / 2
        return self.labels[int(np.argmax(y))], y


# --------------------------------------------------------------------------
# Thread
# --------------------------------------------------------------------------
class EmotionDetector(threading.Thread):
    def __init__(self, state, camera_factory: Callable,
                 on_prediction: Optional[Callable[[Optional[str], Optional[str]], None]] = None):
        super().__init__(name="emotion", daemon=True)
        self.state = state
        self.stop_event = state.stop_event
        self.camera_factory = camera_factory
        self.on_prediction = on_prediction  # used by tools/live_eval.py
        self.smoother = EmotionSmoother()
        self.ready = threading.Event()  # set once the first attempt finished
        self.camera = None
        self.fps = 0.0

    def run(self) -> None:
        try:
            self._run()
        except Exception:
            log.exception("emotion thread crashed; emotion stays neutral")
            self.state.set(camera_ok=False)
        finally:
            self.ready.set()
            if self.camera is not None:
                self.camera.close()

    def _setup(self):
        detector = FaceDetector()
        classifier = None
        if config.EMOTION_MODEL_PATH.exists():
            try:
                classifier = EmotionClassifier()
            except Exception as exc:
                log.error("emotion model failed to load: %s", exc)
        else:
            log.warning("no emotion model at %s - face presence only (see training/)",
                        config.EMOTION_MODEL_PATH)
        return detector, classifier

    _last_crop_t = 0.0

    def _save_crop(self, face: np.ndarray, label: str, scores: np.ndarray) -> None:
        """Debug aid (BMO_SAVE_FACE_CROPS=1): every 3 s keep the face crop the
        model saw, named with its reading and confidence, in logs/faces/ (last
        30 only, never uploaded). Shows whether lighting, angle or framing is
        what makes a reading wrong."""
        now = time.monotonic()
        if now - self._last_crop_t < 3.0:
            return
        self._last_crop_t = now
        try:
            import cv2
            folder = config.LOG_DIR / "faces"
            folder.mkdir(parents=True, exist_ok=True)
            conf = float(np.max(scores)) / max(float(np.sum(scores)), 1e-6)
            cv2.imwrite(str(folder / time.strftime(f"%H%M%S-{label}-{conf:.2f}.jpg")), face)
            for old in sorted(folder.glob("*.jpg"), key=lambda p: p.stat().st_mtime)[:-30]:
                old.unlink()
        except Exception as exc:
            log.debug("could not save face crop: %s", exc)

    def _run(self) -> None:
        detector, classifier = self._setup()
        period = 1.0 / config.EMOTION_FPS
        frames, fps_t0 = 0, time.monotonic()
        while not self.stop_event.is_set():
            if self.camera is None:
                try:
                    self.camera = self.camera_factory()
                    self.camera.open()
                    self.state.set(camera_ok=True)
                except Exception as exc:
                    log.error("camera failed to open: %s (retry in 10 s)", exc)
                    self.camera = None
                    self.state.set(camera_ok=False)
                    self.ready.set()
                    self.state.update_emotion(None, False)
                    self.stop_event.wait(10)
                    continue
            t0 = time.monotonic()
            frame = self.camera.read()
            self.ready.set()
            raw = None
            if frame is None:
                self.state.update_emotion(None, False)
            else:
                box = detector.largest_face(frame)
                if box is None:
                    self.smoother.clear()
                    self.state.update_emotion(None, False)
                else:
                    if classifier is not None:
                        face = crop_face(frame, box)
                        if face.size:
                            raw, scores = classifier.predict(face)
                            if config.SAVE_FACE_CROPS:
                                self._save_crop(face, raw, scores)
                    smoothed = self.smoother.add(raw) if raw else None
                    self.state.update_emotion(smoothed, True)
            if self.on_prediction:
                self.on_prediction(raw, self.state.emotion)
            frames += 1
            if time.monotonic() - fps_t0 >= 5.0:
                self.fps = frames / (time.monotonic() - fps_t0)
                self.state.set(emotion_fps=round(self.fps, 2))
                frames, fps_t0 = 0, time.monotonic()
            self.stop_event.wait(max(0.0, period - (time.monotonic() - t0)))
        detector.close()
