"""Credit safety: call caps, usage logging, mock mode, and the conversation
reply limit that stops background speech from calling Claude forever."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

import config
import llm_guard as LG
import voice_response as V
from state_manager import StateManager

DAY = 24 * 3600


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


# --------------------------------------------------------------------------
# CallBudget
# --------------------------------------------------------------------------
def test_daily_cap_blocks_and_resets_next_day():
    clock = Clock()
    b = LG.CallBudget(daily=3, hourly=100, clock=clock)
    for _ in range(3):
        clock.t += 1500  # spread out so the hourly cap never bites
        b.take()
    with pytest.raises(LG.BudgetExceeded, match="daily"):
        b.take()
    clock.t += DAY
    assert b.take() == 1  # a new day starts a fresh count


def test_hourly_cap_is_a_rolling_hour():
    clock = Clock()
    b = LG.CallBudget(daily=100, hourly=2, clock=clock)
    b.take()
    clock.t += 10
    b.take()
    with pytest.raises(LG.BudgetExceeded, match="hourly"):
        b.take()
    clock.t += 3600 - 5  # first call is now over an hour old
    b.take()


def test_count_survives_a_restart(tmp_path):
    clock = Clock()
    f = tmp_path / "budget.json"
    LG.CallBudget(daily=2, hourly=100, path=f, clock=clock).take()
    clock.t += 60
    LG.CallBudget(daily=2, hourly=100, path=f, clock=clock).take()
    again = LG.CallBudget(daily=2, hourly=100, path=f, clock=clock)
    assert again.used_today == 2
    with pytest.raises(LG.BudgetExceeded):
        again.take()  # restarting BMO doesn't hand out a fresh allowance


def test_corrupt_budget_file_starts_fresh(tmp_path):
    f = tmp_path / "budget.json"
    f.write_text("not json")
    assert LG.CallBudget(daily=2, hourly=2, path=f).used_today == 0


def test_cost_estimate():
    assert LG.cost_usd("claude-haiku-5-5", 1_000_000, 0) == pytest.approx(0.10)
    assert LG.cost_usd("claude-haiku-5-5", 400, 40) == pytest.approx(0.00006)
    assert LG.cost_usd("some-unknown-model", 10, 10) is None


# --------------------------------------------------------------------------
# Brain: cap checked before the network, usage logged after
# --------------------------------------------------------------------------
class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Hello friend!")],
                               stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=420, output_tokens=18))


class Rows:
    def __init__(self):
        self.rows = []

    def log(self, **row):
        self.rows.append(row)


def make_brain(budget):
    rows = Rows()
    brain = V.Brain(budget=budget, usage_csv=rows)
    brain._client = SimpleNamespace(messages=FakeMessages())
    return brain, rows


def test_brain_request_is_small_and_usage_is_logged():
    brain, rows = make_brain(LG.CallBudget(daily=5, hourly=5))
    reply, flagged = brain.reply("hi", "neutral", "chat", [])
    assert reply == "Hello friend!" and not flagged
    sent = brain._client.messages.calls[0]
    assert sent["max_tokens"] == config.CLAUDE_MAX_TOKENS <= 150
    assert sent["output_config"] == {"effort": "low"}
    row = rows.rows[0]
    assert (row["input_tokens"], row["output_tokens"], row["calls_today"]) == (420, 18, 1)
    assert row["cost_usd"] == pytest.approx(LG.cost_usd(config.CLAUDE_MODEL, 420, 18))


def test_no_api_call_once_the_cap_is_reached():
    brain, rows = make_brain(LG.CallBudget(daily=1, hourly=5))
    brain.reply("hi", "neutral", "chat", [])
    with pytest.raises(LG.BudgetExceeded):
        brain.reply("hi again", "neutral", "chat", [])
    assert len(brain._client.messages.calls) == 1 and len(rows.rows) == 1


def test_mock_mode_never_builds_a_client(monkeypatch):
    monkeypatch.setattr(config, "MOCK_LLM", True)
    brain = V.make_brain()
    assert isinstance(brain, LG.MockBrain)
    reply, flagged = brain.reply("hi", "neutral", "chat", [])
    assert reply and not flagged


# --------------------------------------------------------------------------
# Conversation loop
# --------------------------------------------------------------------------
class FakeAudio:
    def play(self, *a, **k):
        return 0.0

    def prepare_playback(self):
        pass

    def play_stream(self, parts, **k):
        for _ in parts:
            pass
        return 0.0

    def play_wav(self, *a, **k):
        return 0.0

    def close(self):
        pass


class SilentTTS:
    def __init__(self):
        self.said = []

    def synth(self, text, cache=False):
        self.said.append(text)
        return np.zeros(10, dtype=np.float32), 16000


class CountingBrain(LG.MockBrain):
    pass


def make_assistant(brain):
    state = StateManager()
    state.set_mode("idle")
    tts = SilentTTS()
    va = V.VoiceAssistant(state, FakeAudio(), wake=None, stt=object(), brain=brain, tts=tts)
    return va, tts


def endless_speech(va):
    """A TV in the background: there is always something to transcribe."""
    def listen(timeout):
        now = time.perf_counter()
        return V.Turn("and in other news today the weather is", now, now, 1.0, 0.5)
    va.listen = listen


def test_background_speech_cannot_keep_calling_claude():
    brain = CountingBrain()
    va, tts = make_assistant(brain)
    endless_speech(va)
    va.converse()
    assert brain.calls == config.MAX_FOLLOWUP_REPLIES
    assert tts.said[-1] == V.CHAT_PAUSE


def test_budget_exceeded_mid_conversation_says_so_and_stops():
    brain, _ = make_brain(LG.CallBudget(daily=2, hourly=50))
    va, tts = make_assistant(brain)
    endless_speech(va)
    va.converse()
    assert len(brain._client.messages.calls) == 2
    assert tts.said[-1] == V.BUDGET_LINE
