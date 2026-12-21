"""End-to-end game flows on the voice thread, with fake audio / TTS.

The fake TTS doubles as the "user": when BMO says a given line, it queues the
button press a player would make next.
"""
import random

import numpy as np
import pytest

import games as G
import voice_response as V
from state_manager import StateManager


class FakeAudio:
    def __init__(self):
        self.sounds = []

    def play(self, *a, **k):
        return 0.0

    def prepare_playback(self):
        pass

    def play_stream(self, parts, **k):
        for _ in parts:
            pass
        return 0.0

    def play_wav(self, path, **k):
        self.sounds.append(path.stem)
        return 0.0

    def record_utterance(self, *a, **k):
        return None, 0.0

    def close(self):
        pass


class ScriptedTTS:
    """Speaks nothing; presses buttons in reply to what BMO says."""

    def __init__(self, state, replies):
        self.state, self.replies, self.said = state, replies, []

    def synth(self, text, cache=False):
        self.said.append(text)
        for trigger, presses in self.replies:
            if trigger in text and presses:
                self.state.post_game_input(presses.pop(0))
                break
        return np.zeros(10, dtype=np.float32), 16000


class Rows:
    def __init__(self):
        self.rows = []

    def log(self, **row):
        self.rows.append(row)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(V, "is_online", lambda: False)


def make_assistant(state, replies):
    tts = ScriptedTTS(state, replies)
    rows = Rows()
    va = V.VoiceAssistant(state, FakeAudio(), wake=None, stt=object(), brain=object(),
                          tts=tts, games_csv=rows, rng=random.Random(0))
    return va, tts, rows


def test_rps_best_of_three_on_buttons(offline):
    state = StateManager()
    state.set_mode("idle")
    # user always plays rock; BMO always picks scissors -> user wins 2-0
    va, tts, rows = make_assistant(state, [(V.RPS_SHOOT, ["left", "left"]),
                                           (V.PLAY_AGAIN, ["quit"])])
    va.rng.choice = lambda moves: "scissors"
    va.play_game(G.RPS, trigger="screen")

    assert state.mode != "game" and state.get("game_kind") == ""
    assert any("you win the game, 2 to 0" in s.lower() for s in tts.said)
    assert tts.said[-1] == V.GAME_BYE
    row = rows.rows[0]
    assert row["game"] == "rps" and row["plays"] == 1 and row["rps_user_wins"] == 1
    assert row["rounds"] == 2 and row["trigger"] == "screen"


def test_rps_green_quits_mid_match(offline):
    state = StateManager()
    state.set_mode("idle")
    va, tts, rows = make_assistant(state, [(V.RPS_SHOOT, ["quit"])])
    va.play_game(G.RPS, trigger="voice")
    assert state.mode != "game"
    assert rows.rows[0]["plays"] == 0


def test_runner_game_over_then_stop(offline, monkeypatch):
    state = StateManager()
    state.set_mode("idle")
    va, tts, rows = make_assistant(state, [(V.PLAY_AGAIN, ["quit"])])

    # stand in for the display thread: the run ends with a score of 42
    real_start = state.start_game

    def start_and_crash(kind, phase):
        real_start(kind, phase)
        state.post_game_sound("bump")
        state.finish_runner(42)
    monkeypatch.setattr(state, "start_game", start_and_crash)

    va.play_game(G.RUNNER, trigger="wellness")
    said = " ".join(tts.said)  # spoken sentence by sentence
    assert "You scored 42" in said and "new high score" in said
    assert "bump" in va.audio.sounds
    assert state.get("runner_best") == 42 and state.mode != "game"
    assert rows.rows[0]["score"] == 42 and rows.rows[0]["plays"] == 1


def test_choosing_a_game_offline_defaults_to_the_jump_game(offline):
    state = StateManager()
    va, _, _ = make_assistant(state, [])
    assert va._choose_game() == G.RUNNER


def test_game_button_raises_the_speech_interrupt():
    state = StateManager()
    state.post_game_input("left")
    assert state.speech_interrupt.is_set()


def test_game_line_is_skipped_when_the_player_already_pressed(offline):
    state = StateManager()
    va, tts, _ = make_assistant(state, [])
    state.post_game_input("left")
    va._game_say(V.RPS_SHOOT)
    assert tts.said == []                        # BMO doesn't make them wait
    assert state.take_game_input(0) == "left"    # and the press still counts


def test_game_lines_are_spoken_as_interruptible(offline):
    state = StateManager()
    va, tts, _ = make_assistant(state, [])
    calls = []
    va.audio.play = lambda *a, **k: calls.append(k) or 0.0
    va._game_say(V.RPS_SHOOT)
    assert calls and calls[0]["interruptible"] is True


def test_audio_stops_an_interruptible_line_on_a_game_press():
    from hw.audio_io import AudioIO
    state = StateManager()
    audio = AudioIO.__new__(AudioIO)  # no sound card needed for this check
    audio.state, audio.stop_event = state, state.stop_event
    import threading
    audio._abort_playback = threading.Event()
    state.post_game_input("a")
    assert audio._should_stop(interruptible=True)
    assert not audio._should_stop(interruptible=False)  # chimes / jump sounds play on


def test_game_lines_are_short():
    for line in (V.RUNNER_INTRO, V.RPS_INTRO, V.RPS_NO_PICK, V.PLAY_AGAIN, V.GAME_BYE,
                 G.result_line("rock", "scissors"), G.result_line("rock", "paper")):
        assert len(line.split()) <= 9, line


class SlowAudio(FakeAudio):
    """Pretends playback takes ``seconds`` and checks the caption meanwhile."""

    def __init__(self, state, seconds):
        super().__init__()
        self.state, self.seconds, self.caption_seen = state, seconds, []

    def play(self, *a, **k):
        self.state.clock = lambda: self.t0 + self.seconds  # time passes while talking
        s = self.state.snapshot()
        self.caption_seen.append(s.caption_until > self.state.clock())
        return 0.0


def test_caption_stays_up_for_a_long_reply_then_lingers_briefly(offline):
    import config
    state = StateManager()
    va, _, _ = make_assistant(state, [])
    audio = SlowAudio(state, seconds=20)  # longer than the old fixed 6 s
    audio.t0 = state.clock()
    va.audio = audio
    va.say("A long reply that takes twenty seconds to speak.", cache=True)
    assert audio.caption_seen == [True]            # still up at the end of speech
    left = state.snapshot().caption_until - state.clock()
    assert 0 < left <= config.CAPTION_LINGER_S + 0.5


def test_silent_caption_gets_reading_time():
    assert V.reading_time("one two three") == 3.0
    assert V.reading_time("word " * 300) == 12.0
