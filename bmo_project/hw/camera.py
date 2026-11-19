"""One camera interface for both run modes.

Pi 5: Picamera2 (``cv2.VideoCapture(0)`` does NOT work with libcamera on Pi 5).
Laptop: OpenCV webcam. Imports are lazy so neither machine needs the other's
libraries. ``read()`` always returns a BGR uint8 frame (what OpenCV expects)
or None.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

import config

log = logging.getLogger(__name__)


class Camera:
    def open(self) -> None: ...
    def read(self) -> Optional[np.ndarray]: ...
    def close(self) -> None: ...


class PiCamera(Camera):
    def __init__(self, size=config.CAMERA_SIZE):
        self.size = size
        self.cam = None

    def open(self) -> None:
        from picamera2 import Picamera2  # apt: python3-picamera2
        self.cam = Picamera2()
        # libcamera naming: "RGB888" yields B,G,R byte order in numpy = OpenCV BGR.
        cfg = self.cam.create_preview_configuration(
            main={"size": self.size, "format": "RGB888"})
        self.cam.configure(cfg)
        self.cam.start()
        log.info("Picamera2 started at %s", self.size)

    def read(self) -> Optional[np.ndarray]:
        if self.cam is None:
            return None
        frame = self.cam.capture_array("main")
        if frame.ndim == 3 and frame.shape[2] == 4:  # XBGR8888 -> drop alpha
            frame = frame[:, :, :3]
        return frame

    def close(self) -> None:
        if self.cam is not None:
            try:
                self.cam.stop()
                self.cam.close()
            except Exception as exc:
                log.debug("camera close: %s", exc)
            self.cam = None


class WebCamera(Camera):
    def __init__(self, index: int = int(os.getenv("BMO_CAMERA_INDEX", "0")),
                 size=config.CAMERA_SIZE):
        self.index = index
        self.size = size
        self.cap = None

    def open(self) -> None:
        import cv2
        # Windows' default MSMF backend takes ~10 s to open; DirectShow < 1 s.
        api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(self.index, api)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        if not self.cap.isOpened():
            raise RuntimeError(f"webcam {self.index} could not be opened")
        log.info("webcam %s opened", self.index)

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def make_camera() -> Camera:
    return PiCamera() if config.IS_PI else WebCamera()
