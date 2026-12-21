import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeClock:
    """Injectable clock so time-based rules are tested without sleeping."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def state(clock):
    from state_manager import StateManager
    s = StateManager(clock=clock)
    s.set_mode("idle")
    return s


@pytest.fixture(autouse=True)
def no_weather_prefetch(monkeypatch):
    """Tests never fetch the forecast in the background."""
    import live_info
    monkeypatch.setattr(live_info, "prefetch", lambda: None)
