import numpy as np
import pytest

from tts import TextToSpeech, bmo_effect, pitch_ratio, resample_faster, robotize, speakable


@pytest.mark.parametrize("text, spoken", [
    ("Hi! I'm BMO!", "Hi! I'm Beemo!"),
    ("bmo is happy", "Beemo is happy"),
    ("Hey B-MO", "Hey Beemo"),
    ("B.M.O. says hi", "Beemo. says hi"),
    ("Bye BMO.", "Bye Beemo."),
    ("BMO's turn", "Beemo's turn"),
    ("two BMOs", "two Beemos"),
])
def test_speakable_says_beemo(text, spoken):
    assert speakable(text) == spoken


@pytest.mark.parametrize("text", ["ABMO", "BMOX", "submodule", "Bemo", "B and M and O"])
def test_speakable_leaves_other_words(text):
    assert speakable(text) == text


def test_pitch_ratio():
    assert pitch_ratio(12) == pytest.approx(2.0)
    assert pitch_ratio(0) == 1.0


def _freq(x, rate):
    spec = np.abs(np.fft.rfft(x))
    return np.argmax(spec) * rate / len(x)


def test_resample_faster_raises_pitch_and_shortens():
    rate = 22050
    t = np.arange(rate) / rate
    x = np.sin(2 * np.pi * 200 * t).astype(np.float32)
    y = resample_faster(x, pitch_ratio(5))
    assert len(y) == pytest.approx(len(x) / pitch_ratio(5), rel=0.02)
    assert _freq(y, rate) == pytest.approx(200 * pitch_ratio(5), rel=0.02)


def test_robotize_off_is_identity_and_on_keeps_length():
    x = np.random.default_rng(0).uniform(-0.5, 0.5, 4000).astype(np.float32)
    assert np.array_equal(robotize(x, 16000, 0.0), x)
    y = robotize(x, 16000, 0.5)
    assert y.shape == x.shape and y.dtype == np.float32


def test_bmo_effect_normalises_and_handles_empty():
    x = 0.1 * np.sin(np.linspace(0, 200, 8000)).astype(np.float32)
    y = bmo_effect(x, 16000, 5, 0.3)
    assert np.max(np.abs(y)) == pytest.approx(0.9, rel=1e-3)
    assert len(bmo_effect(np.zeros(0, np.float32), 16000, 5, 0.3)) == 0


def test_cache_key_changes_with_voice_settings():
    a = TextToSpeech(engine="piper", piper_voice="v1", pitch_st=5, speed=1.1, robot=0.3)
    b = TextToSpeech(engine="piper", piper_voice="v1", pitch_st=6, speed=1.1, robot=0.3)
    c = TextToSpeech(engine="piper", piper_voice="v2", pitch_st=5, speed=1.1, robot=0.3)
    assert len({a.settings_key(), b.settings_key(), c.settings_key()}) == 3


def test_falls_back_when_no_engine_works(monkeypatch):
    import tts
    t = TextToSpeech(engine="piper", piper_voice="does-not-exist")
    monkeypatch.setattr(tts, "_gtts_synth", lambda text: (_ for _ in ()).throw(RuntimeError("offline")))
    with pytest.raises(tts.OfflineError):
        t._render("hello")
