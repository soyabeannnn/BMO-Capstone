"""Talking mouth: steady flap, and the same movement at any volume."""
import numpy as np

from display import MouthFlap


def run(levels, step=0.02):
    m, out = MouthFlap(), []
    for i, lv in enumerate(levels):
        out.append(m.update(lv, i * step))
    return out


def test_mouth_does_not_flicker_on_jittery_speech():
    rng = np.random.default_rng(0)
    levels = np.clip(0.07 + 0.05 * rng.standard_normal(150), 0, 1)  # noisy middle level
    states = run(levels)
    changes = sum(a != b for a, b in zip(states, states[1:]))
    assert changes <= 150 * 0.02 / 0.07  # never faster than the minimum hold times


def test_mouth_opens_for_speech_and_closes_in_pauses():
    levels = [0.5] * 20 + [0.0] * 20
    states = run(levels)
    assert any(states[:20]) and not states[-1]


def test_mouth_level_ignores_volume():
    """AudioIO measures the voice before the volume is applied."""
    import threading
    from hw.audio_io import AudioIO
    from state_manager import StateManager

    class Out:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def write(self, chunk): pass

    peaks = {}
    for vol in (20, 100):
        state = StateManager()
        state._s.volume = vol
        seen = []
        state.set_mouth_level = seen.append
        a = AudioIO.__new__(AudioIO)
        a.state, a.stop_event = state, state.stop_event
        a._lock, a._abort_playback, a._in_stream = threading.RLock(), threading.Event(), None
        a._take_prepared = lambda: Out()
        a.close_capture = lambda: None
        tone = 0.2 * np.sin(np.linspace(0, 400, 48000)).astype(np.float32)
        a.play(tone, 48000, drive_mouth=True)
        peaks[vol] = max(seen)
    assert peaks[20] == peaks[100] > 0.5
