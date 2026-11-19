"""On-device "Hey B-MO" detection with openWakeWord.

Privacy rule: audio is only ever scored locally here; nothing leaves the Pi
until the wake word fires or B1 is pressed.

The custom model (models/hey_bmo.onnx or .tflite) doesn't exist yet. Until it
does, ``WakeWordDetector.available`` is False and BMO runs with B1 only - the
voice thread checks this, so nothing else has to change when the model lands.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

import config

log = logging.getLogger(__name__)


class WakeWordDetector:
    def __init__(self, model_path: Path = config.WAKE_WORD_MODEL_PATH,
                 threshold: float = config.WAKE_WORD_THRESHOLD):
        self.threshold = threshold
        self.model = None
        self.available = False
        if not config.WAKE_WORD_ENABLED:
            log.info("wake word disabled by config; use B1 to talk")
            return
        if not Path(model_path).exists():
            log.warning("no wake word model at %s; use B1 to talk", model_path)
            return
        try:
            from openwakeword.model import Model
            framework = "onnx" if str(model_path).endswith(".onnx") else "tflite"
            self.model = Model(wakeword_models=[str(model_path)],
                               inference_framework=framework)
            self.available = True
            log.info("wake word model loaded: %s", model_path.name)
        except Exception as exc:
            log.error("wake word disabled, could not load model: %s", exc)

    def process(self, chunk16k: np.ndarray) -> bool:
        """Feed 80 ms (1280 samples) of int16 16 kHz audio; True on detection."""
        if not self.available:
            return False
        scores = self.model.predict(chunk16k)
        return max(scores.values(), default=0.0) >= self.threshold

    def reset(self) -> None:
        """Clear the model's internal buffers so old audio can't re-trigger."""
        if self.available:
            self.model.reset()
