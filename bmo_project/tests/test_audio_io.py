"""Mic low-cut filter (fixes the INMP441 start-up drift)."""
import numpy as np
import pytest



def test_lowcut_removes_mic_startup_drift_but_keeps_voice():
    """The INMP441 starts with a big DC drift; the low-cut must kill it fast
    while a voice-band tone passes through almost unchanged."""
    from hw.audio_io import LowCut
    rate = 16000
    t = np.arange(rate) / rate
    drift = 20000 * np.exp(-t / 0.3)                 # slow start-up drift
    voice = 1000 * np.sin(2 * np.pi * 300 * t)       # 300 Hz "speech"
    lc = LowCut(80, rate)
    out = np.concatenate([lc(c) for c in np.array_split((drift + voice).astype(np.int16), 20)])
    tail = out[rate // 10:].astype(float)            # after 0.1 s
    assert abs(tail.mean()) < 50                     # drift gone
    assert 600 < np.sqrt((tail ** 2).mean()) < 760   # voice RMS ~707 kept


def test_lowcut_off_passes_audio_through():
    from hw.audio_io import LowCut
    x = np.arange(100, dtype=np.int16)
    assert np.array_equal(LowCut(0, 16000)(x), x)


def test_quiet_speech_is_boosted_but_capped():
    from hw.audio_io import boost_quiet_speech
    quiet = (300 * np.sin(np.linspace(0, 100, 16000))).astype(np.int16)
    out = boost_quiet_speech(quiet, max_boost=8.0)
    assert np.abs(out).max() == pytest.approx(300 * 8, rel=0.01)   # capped at 8x
    medium = (8000 * np.sin(np.linspace(0, 100, 16000))).astype(np.int16)
    assert np.abs(boost_quiet_speech(medium)).max() == pytest.approx(0.6 * 32767, rel=0.01)


def test_loud_speech_is_left_alone():
    from hw.audio_io import boost_quiet_speech
    loud = (30000 * np.sin(np.linspace(0, 100, 16000))).astype(np.int16)
    assert np.array_equal(boost_quiet_speech(loud), loud)


def test_soft_voice_over_a_quiet_room_is_detected():
    """Pi settings: room ~20 RMS, a soft voice ~150 RMS must count as speech."""
    from hw.audio_io import Endpointer
    ep = Endpointer(frame_s=0.03, rms_min=80, noise_factor=3, start_timeout_s=3)
    room = lambda: (20 * np.random.default_rng(1).standard_normal(480)).astype(np.int16)
    voice = (150 * np.sqrt(2) * np.sin(np.linspace(0, 60, 480))).astype(np.int16)
    for _ in range(10):
        assert ep.feed(room()) == "wait"
    status = [ep.feed(voice) for _ in range(3)][-1]
    assert status == "speech" and ep.loudest >= 140
