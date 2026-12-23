"""Hold red + green for 3 s to close BMO without the touch screen."""
import time

from hw.buttons import ExitCombo, GpioButtons
from state_manager import EventType, StateManager


def test_fires_only_after_the_full_hold():
    c = ExitCombo(hold_s=3.0)
    assert c.update(True, 0.0) == 3.0 and not c.fired
    assert c.update(True, 2.9) is not None and not c.fired
    c.update(True, 3.0)
    assert c.fired


def test_letting_go_resets_the_countdown():
    c = ExitCombo(hold_s=3.0)
    c.update(True, 0.0)
    c.update(True, 2.5)
    assert c.update(False, 2.6) is None
    c.update(True, 3.0)          # pressed again: starts from zero
    c.update(True, 5.5)
    assert not c.fired
    c.update(True, 6.0)
    assert c.fired


def test_one_button_alone_never_closes():
    c = ExitCombo(hold_s=3.0)
    for t in range(10):
        c.update(False, float(t))
    assert not c.fired


def test_holding_both_posts_close_and_shows_countdown(monkeypatch):
    import config
    monkeypatch.setattr(config, "EXIT_COMBO_HOLD_S", 0.3)
    monkeypatch.setattr("hw.buttons.ExitCombo.__init__.__defaults__", (0.3,))
    state = StateManager()
    gb = GpioButtons(state)
    seen = []
    real_set = state.set
    state.set = lambda **k: (seen.append(k.get("exit_hold_left")), real_set(**k))
    gb._watch_exit_combo(lambda: True)        # returns once it fires
    ev = state.events.get_nowait()
    assert ev.type == EventType.CLOSE and ev.source == "combo"
    assert any(v and v > 0 for v in seen)     # the countdown was shown
