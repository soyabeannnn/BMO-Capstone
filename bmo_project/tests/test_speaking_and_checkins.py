"""BMO speaks its first sentence while the rest is made; check-ins are logged."""
import threading

import numpy as np
import pytest

import voice_response as V
from tts import OfflineError, split_sentences


def test_split_sentences():
    assert split_sentences("Hello.") == ["Hello."]
    assert split_sentences("Yay! That sounds really fun to me. Let's go!") == [
        "Yay! That sounds really fun to me.", "Let's go!"]
    text = "It is 29.5 degrees in Ipoh today. Bring some water with you!"
    assert len(split_sentences(text)) == 2 and " ".join(split_sentences(text)) == text


class Audio:
    def __init__(self):
        self.played, self.on_first = [], None

    def play(self, mono, rate, **k):
        self.played.append(len(mono))
        return 1.0

    def prepare_playback(self):
        pass

    def play_stream(self, parts, **k):
        for mono, _ in parts:
            self.played.append(len(mono))
            if len(self.played) == 1 and self.on_first:
                self.on_first()
        return 1.0

    def close(self):
        pass


class TTS:
    """The audio "length" is the sentence length, so order can be checked."""
    def __init__(self, fail_after=None):
        self.said, self.fail_after, self.gate = [], fail_after, None

    def synth(self, text, cache=False):
        if self.said and self.gate:
            assert self.gate.wait(5), "first sentence was not played before the second was made"
        if self.fail_after is not None and len(self.said) >= self.fail_after:
            raise OfflineError("no voice")
        self.said.append(text)
        return np.zeros(len(text), np.float32), 16000


class Rows(list):
    def log(self, **row):
        self.append(row)


REPLY = "This is the first sentence. This is the second one. And this is the third."


def make(state, tts, audio=None):
    rows = Rows()
    va = V.VoiceAssistant(state, audio or Audio(), wake=None, stt=object(), brain=object(),
                          tts=tts, checkins_csv=rows)
    return va, rows


def test_first_sentence_plays_before_the_rest_is_made(state):
    audio, tts = Audio(), TTS()
    tts.gate = threading.Event()
    audio.on_first = tts.gate.set
    va, _ = make(state, tts, audio)
    assert va.say(REPLY)[1] == 1.0
    assert audio.played == [len(s) for s in split_sentences(REPLY)]


def test_failure_midway_keeps_what_was_said(state):
    audio = Audio()
    va, _ = make(state, TTS(fail_after=1), audio)
    assert va.say(REPLY)[1] == 1.0 and len(audio.played) == 1


def test_cached_phrases_stay_whole(state):
    tts = TTS()
    va, _ = make(state, tts)
    va.say(REPLY, cache=True)
    assert tts.said == [REPLY]


@pytest.mark.parametrize("answers,outcome,activities", [
    ([None], "no_reply", ""),
    (["not now"], "not_now", ""),
    (["I'm just tired"], "corrected", ""),
    (["yes", "a joke please", "I feel better"], "feels_better", "encourage"),
])
def test_checkin_is_logged(state, monkeypatch, answers, outcome, activities):
    monkeypatch.setattr(V, "is_online", lambda: True)
    va, rows = make(state, TTS())
    state.set(emotion="sad")
    replies = iter(answers)
    monkeypatch.setattr(va, "ask", lambda *a, **k: next(replies))
    va.checkin(auto=True)
    assert len(rows) == 1
    row = rows[0]
    assert (row["trigger"], row["emotion"], row["outcome"]) == ("auto", "sad", outcome)
    assert row["activities"] == activities and row["duration_s"] >= 0


def test_safety_during_a_checkin_is_logged(state, monkeypatch):
    va, rows = make(state, TTS())

    def ask(*a, **k):
        va.safety()
        raise V.SafetyStop()
    monkeypatch.setattr(va, "ask", ask)
    va.checkin(auto=False)
    assert rows[0]["outcome"] == "safety" and rows[0]["trigger"] == "button"


# --------------------------------------------------------------------------
# The speaker is opened early, but never while recording
# --------------------------------------------------------------------------
class FakeSD:
    def __init__(self):
        self.events = []
        sd = self

        class Stream:
            def __init__(self, kind):
                self.kind = kind
                sd.events.append(f"open {kind}")

            def start(self):
                pass

            stop = start

            def close(self):
                sd.events.append(f"close {self.kind}")

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()

            def read(self, n):
                return np.zeros((n, 1), np.int32), False

            def write(self, x):
                sd.events.append("sound") if "sound" not in sd.events else None
        self.OutputStream = lambda **k: Stream("speaker")
        self.InputStream = lambda **k: Stream("mic")


def make_io(state):
    from hw.audio_io import AudioIO
    io = AudioIO(state)
    io._sd = FakeSD()
    return io, io._sd.events


def test_prepared_speaker_is_used_once(state):
    io, events = make_io(state)
    io.read16k(480)
    io._prepare()
    assert events == ["open mic", "close mic", "open speaker"]
    assert io.play(np.ones(100, np.float32), 48000) is not None
    assert events[3:] == ["sound", "close speaker"]


def test_unused_speaker_is_closed_before_recording(state):
    io, events = make_io(state)
    io._prepare()
    io.read16k(480)
    assert events == ["open speaker", "close speaker", "open mic"]
    io.close()
    assert events[-1] == "close mic"
