import numpy as np

from hw.audio_io import (Endpointer, capture_to_16k, load_wav, mono_to_stereo, rms_int16,
                         save_wav, volume_gain)


def _capture_block(seconds=0.5, rate=48_000):
    """Fake I2S capture: 440 Hz tone on LEFT, loud garbage on RIGHT."""
    t = np.arange(int(rate * seconds)) / rate
    left = (0.5 * np.sin(2 * np.pi * 440 * t) * 2**31).astype(np.int32)
    right = np.full_like(left, 2**31 - 1)
    return np.stack([left, right], axis=1)


def test_int32_left_to_int16_16k():
    block = _capture_block()
    out = capture_to_16k(block, gain=1.0)
    assert out.dtype == np.int16
    assert len(out) == len(block) // 3           # 48 k -> 16 k
    # tone survived at ~0.5 amplitude; the saturated right channel was dropped
    peak = np.abs(out[100:-100]).max()
    assert 0.4 * 32767 < peak < 0.6 * 32767


def test_gain_is_applied():
    block = _capture_block()
    loud = rms_int16(capture_to_16k(block, gain=1.0))
    quiet = rms_int16(capture_to_16k(block, gain=0.4))
    assert abs(quiet / loud - 0.4) < 0.02


def test_mono_to_stereo_duplicates_both_channels():
    mono = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    st = mono_to_stereo(mono)
    assert st.shape == (3, 2)
    assert np.array_equal(st[:, 0], mono) and np.array_equal(st[:, 1], mono)


def test_volume_gain_bounds():
    assert volume_gain(0) == 0.0
    assert volume_gain(100) == 1.0
    assert volume_gain(150) == 1.0
    assert 0 < volume_gain(50) < 0.5


def test_wav_roundtrip(tmp_path):
    x = (0.3 * np.sin(np.linspace(0, 20, 1000))).astype(np.float32)
    save_wav(tmp_path / "a.wav", x, 24_000)
    y, rate = load_wav(tmp_path / "a.wav")
    assert rate == 24_000 and len(y) == 1000
    assert np.max(np.abs(x - y)) < 1e-3


def _frames(level, n, size=480):
    rng = np.random.default_rng(0)
    return [(rng.standard_normal(size) * level).astype(np.int16) for _ in range(n)]


def test_endpointer_stops_after_silence():
    ep = Endpointer(frame_s=0.03, silence_end_s=1.5, start_timeout_s=5)
    statuses = [ep.feed(f) for f in _frames(50, 10)]        # quiet room
    statuses += [ep.feed(f) for f in _frames(4000, 30)]     # ~0.9 s speech
    assert "speech" in statuses
    out = [ep.feed(f) for f in _frames(50, 60)]             # 1.8 s silence
    assert "done" in out
    assert out.index("done") * 0.03 >= 1.45


def test_endpointer_times_out_without_speech():
    ep = Endpointer(frame_s=0.03, start_timeout_s=1.0)
    out = [ep.feed(f) for f in _frames(50, 40)]
    assert out[-1] == "timeout" or "timeout" in out


def test_endpointer_ignores_click():
    ep = Endpointer(frame_s=0.03, start_timeout_s=5)
    for f in _frames(50, 10):
        ep.feed(f)
    assert ep.feed(_frames(8000, 1)[0]) == "wait"   # one loud frame is not speech
    assert not ep.started
