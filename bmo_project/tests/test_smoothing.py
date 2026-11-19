from emotion_detector import EmotionSmoother, crop_face

import numpy as np


def test_mode_of_last_five():
    s = EmotionSmoother(5)
    for label in ["happy", "sad", "happy", "neutral", "happy"]:
        out = s.add(label)
    assert out == "happy"


def test_single_glitch_is_ignored():
    s = EmotionSmoother(5)
    for _ in range(5):
        s.add("neutral")
    assert s.add("angry") == "neutral"


def test_window_slides():
    s = EmotionSmoother(5)
    for _ in range(5):
        s.add("neutral")
    for _ in range(3):
        out = s.add("sad")
    assert out == "sad"


def test_tie_goes_to_most_recent():
    s = EmotionSmoother(4)
    for label in ["happy", "happy", "sad", "sad"]:
        out = s.add(label)
    assert out == "sad"


def test_empty_and_clear():
    s = EmotionSmoother()
    assert s.current() is None
    s.add("happy")
    s.clear()
    assert s.current() is None


def test_crop_face_clamps_to_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    crop = crop_face(frame, (600, 440, 100, 100))
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    assert crop.shape[0] <= 480 and crop.shape[1] <= 640
