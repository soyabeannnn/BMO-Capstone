"""Live facts for Claude: the date/time on every call, and a real forecast
for weather questions (no network in these tests)."""
import datetime as dt
from types import SimpleNamespace

import pytest

import intents
import live_info
import voice_response as V

FORECAST = {
    "current": {"temperature_2m": 29.4, "weather_code": 2},
    "daily": {
        "time": ["2026-12-19", "2026-12-20", "2026-12-21"],
        "temperature_2m_min": [24.1, 23.6, 24.0],
        "temperature_2m_max": [32.2, 31.0, 33.4],
        "precipitation_probability_max": [40, 85, 10],
        "weather_code": [3, 95, 1],
    },
}


@pytest.mark.parametrize("text,weather", [
    ("what's the weather like tomorrow", True),
    ("will it rain today?", True),
    ("do I need an umbrella", True),
    ("cuaca esok macam mana", True),
    ("I don't know whether to study", False),
    ("tell me a joke", False),
])
def test_weather_intent(text, weather):
    assert intents.is_weather(text) is weather


def test_forecast_summary_reads_naturally():
    s = live_info.summarise_forecast(FORECAST, "Bandar Sunway")
    assert "Right now in Bandar Sunway: 29 C, partly cloudy." in s
    assert "Tomorrow (2026-12-20): 24 to 31 C, thunderstorms, 85% chance of rain." in s
    assert "Today" in s and "day after tomorrow" in s


def test_forecast_summary_survives_missing_fields():
    assert live_info.summarise_forecast({}, "X") == ""
    partial = {"daily": {"time": ["2026-12-19"], "temperature_2m_min": [20],
                         "temperature_2m_max": [30]}}
    assert "20 to 30 C" in live_info.summarise_forecast(partial, "X")


def test_weather_lookup_failure_returns_none(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(live_info, "_cache", {})
    monkeypatch.setattr(live_info.urllib.request, "urlopen", boom)
    assert live_info.weather_facts() is None


def test_now_text():
    assert live_info.now_text(dt.datetime(2026, 12, 19, 17, 5)) == "Saturday 19 December 2026, 5:05 pm"
    assert live_info.now_text(dt.datetime(2026, 12, 20, 0, 30)).endswith("12:30 am")


class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Bring an umbrella!")],
                               stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=400, output_tokens=10))


def test_date_and_weather_reach_the_system_prompt():
    brain = V.Brain()
    brain._client = SimpleNamespace(messages=FakeMessages())
    brain.reply("weather tomorrow?", "neutral", "chat", [], facts="Tomorrow: thunderstorms.")
    system = " ".join(block["text"] for block in brain._client.messages.calls[0]["system"])
    assert "It is now " in system and "Tomorrow: thunderstorms." in system
    assert "no internet" in system  # so it says it can't check other live things


def test_weather_question_fetches_the_forecast(monkeypatch):
    seen = {}

    class Brain:
        def reply(self, text, emotion, mode, history, facts=""):
            seen["facts"] = facts
            return "It will storm tomorrow.", False

    monkeypatch.setattr(live_info, "weather_facts", lambda place="": "Tomorrow: thunderstorms.")
    va = V.VoiceAssistant(V_state(), _Audio(), wake=None, stt=object(), brain=Brain(), tts=_TTS())
    va.respond(V.Turn("what's the weather tomorrow", 0, 0, 0, 0))
    assert "Tomorrow: thunderstorms." in seen["facts"]
    va.respond(V.Turn("tell me a joke", 0, 0, 0, 0))
    assert seen["facts"] == ""  # no lookup for other questions


def V_state():
    from state_manager import StateManager
    s = StateManager()
    s.set_mode("idle")
    return s


class _Audio:
    def play(self, *a, **k):
        return 0.0

    def prepare_playback(self):
        pass

    def play_stream(self, parts, **k):
        for _ in parts:
            pass
        return 0.0

    def close(self):
        pass


class _TTS:
    def synth(self, text, cache=False):
        import numpy as np
        return np.zeros(10, dtype=np.float32), 16000


# --------------------------------------------------------------------------
# Weather for any place
# --------------------------------------------------------------------------
@pytest.mark.parametrize("text,place", [
    ("What's the weather like tomorrow?", ""),
    ("Can you tell me about the weather in bujang?", "bujang"),
    ("what's the weather in Subang Jaya tomorrow morning", "subang jaya"),
    ("weather in KL please", "kuala lumpur"),
    ("will it rain in Penang this weekend?", "penang"),
    ("will it rain in the morning", ""),
    ("is it going to rain in an hour", ""),
    ("will it rain in 2 hours", ""),
    ("what's the forecast for tomorrow", ""),
    ("what's the forecast for tomorrow in London", "london"),
    ("cuaca di ipoh esok", "ipoh"),
    ("is it raining at my house", ""),
    ("tell me a joke in malay", ""),
])
def test_weather_place(text, place):
    assert intents.weather_place(text) == place


def test_ambiguous_names_prefer_malaysia_but_not_blindly():
    subang = [{"name": "Subang", "country_code": "ID", "population": 137234},
              {"name": "Subang Jaya", "country_code": "MY", "population": 708296}]
    london = [{"name": "London", "country_code": "GB", "population": 8961989},
              {"name": "London", "country_code": "MY", "population": None}]
    assert live_info.pick_place(subang)["name"] == "Subang Jaya"
    assert live_info.pick_place(london)["country_code"] == "GB"
    assert live_info.pick_place([]) is None


def _fake_web(monkeypatch, places):
    calls = []

    def get(url, params, timeout):
        calls.append((url, params))
        return {"results": places} if url == live_info.GEOCODE_URL else FORECAST
    monkeypatch.setattr(live_info, "_cache", {})
    monkeypatch.setattr(live_info, "_get_json", get)
    return calls


def test_named_place_is_looked_up_and_only_its_name_is_sent(monkeypatch):
    calls = _fake_web(monkeypatch, [{"name": "Ipoh", "admin1": "Perak", "country": "Malaysia",
                                     "country_code": "MY", "latitude": 4.6, "longitude": 101.1}])
    facts = live_info.weather_prompt("I'm so sad, will it rain in Ipoh tomorrow?")
    assert "Ipoh, Perak, Malaysia" in facts
    assert calls[0][1]["name"] == "ipoh" and calls[1][1]["latitude"] == 4.6
    assert "sad" not in str(calls)


def test_unknown_place_asks_again(monkeypatch):
    _fake_web(monkeypatch, [])
    assert "say the place again" in live_info.weather_prompt("weather in blorptown")


def test_home_forecast_is_reused_then_refreshed(monkeypatch):
    calls = _fake_web(monkeypatch, [])
    now = [1000.0]
    monkeypatch.setattr(live_info.time, "monotonic", lambda: now[0])
    live_info.weather_facts()
    live_info.weather_facts()
    assert len(calls) == 1
    now[0] += live_info.config.WEATHER_CACHE_S + 1
    live_info.weather_facts()
    assert len(calls) == 2
