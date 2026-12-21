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
