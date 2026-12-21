"""Speech-to-text engine choice and the free recognizer's error handling (no network)."""
import numpy as np
import pytest
import speech_recognition as sr

import voice_response as vr


def test_auto_uses_free_without_a_key_file(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json"))
    assert vr.SpeechToText("auto").engine == "free"
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS")
    assert vr.SpeechToText("auto").engine == "free"


def test_explicit_engine_is_kept():
    assert vr.SpeechToText("cloud").engine == "cloud"
    assert vr.SpeechToText("free").engine == "free"


def _with_result(monkeypatch, result):
    def fake(self, audio, language="en-US"):
        assert isinstance(audio, sr.AudioData)
        assert audio.sample_rate == 16000 and audio.sample_width == 2
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(sr.Recognizer, "recognize_google", fake)


def test_free_returns_the_words(monkeypatch):
    _with_result(monkeypatch, " what's the weather ")
    assert vr.SpeechToText("free").transcribe(np.zeros(16000, np.int16)) == "what's the weather"


def test_free_no_words_is_empty_so_bmo_says_didnt_catch(monkeypatch):
    _with_result(monkeypatch, sr.UnknownValueError())
    assert vr.SpeechToText("free").transcribe(np.zeros(16000, np.int16)) == ""


def test_free_network_error_is_offline(monkeypatch):
    _with_result(monkeypatch, sr.RequestError("no internet"))
    with pytest.raises(vr.OfflineError):
        vr.SpeechToText("free").transcribe(np.zeros(16000, np.int16))


def test_auto_uses_cloud_once_the_key_file_exists(monkeypatch, tmp_path):
    pytest.importorskip("google.cloud.speech")
    key = tmp_path / "key.json"
    key.write_text("{}")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(key))
    assert vr.SpeechToText("auto").engine == "cloud"


def test_relative_key_path_is_found_from_any_folder(monkeypatch):
    import config
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "google-stt-key.json")
    config._resolve_google_key()
    import os
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(config.BASE_DIR / "google-stt-key.json")
