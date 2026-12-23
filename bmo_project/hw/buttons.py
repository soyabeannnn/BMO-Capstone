"""Front buttons B1-B7 and the TTP223 petting sensor.

Pi: gpiozero (RPi.GPIO does not support the Pi 5's RP1 chip). The buttons are
3-pin modules (VCC/OUT/GND on 3.3 V) that drive their output, so there is no
internal pull: ``pull_up=None`` + an explicit ``active_state``. Their active
level is not yet confirmed with a meter, hence BMO_BUTTON_ACTIVE_HIGH.

Callbacks only post an event to the StateManager queue - never slow work in a
gpiozero callback thread.

Laptop: the display loop maps keys 1-7, P, the arrows and space to the same
events (KEY_EVENTS).

Exit combo: holding red (B1) + green (B7) together for 3 s closes BMO, so it
can be shut down without the touch screen (ExitCombo, polled 20x a second).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, List, Optional

import config
from state_manager import EventType, StateManager

log = logging.getLogger(__name__)

BUTTON_EVENTS: Dict[str, EventType] = {
    "B1": EventType.TALK,
    "B2": EventType.SHOW_EMOTION,
    "B3": EventType.WELLNESS,
    "B4": EventType.TOGGLE_FACE,
    "B5": EventType.VOLUME_UP,
    "B6": EventType.VOLUME_DOWN,
    "B7": EventType.MUTE,
}

# pygame key names -> events (laptop simulation; also handy on the Pi with a keyboard)
KEY_EVENTS: Dict[str, EventType] = {
    "1": EventType.TALK,
    "2": EventType.SHOW_EMOTION,
    "3": EventType.WELLNESS,
    "4": EventType.TOGGLE_FACE,
    "5": EventType.VOLUME_UP,
    "6": EventType.VOLUME_DOWN,
    "7": EventType.MUTE,
    "p": EventType.PET,
    # arrows mirror the physical D-pad and space the red button, so games
    # play naturally on a laptop keyboard ("g" opens the game picker: display.py)
    "space": EventType.TALK,
    "up": EventType.VOLUME_UP,
    "down": EventType.VOLUME_DOWN,
    "left": EventType.TOGGLE_FACE,
    "right": EventType.SHOW_EMOTION,
}

_REPEATING = {EventType.VOLUME_UP, EventType.VOLUME_DOWN}


class ExitCombo:
    """Hold-both-buttons-to-close logic, kept free of GPIO so it can be tested.

    ``update(both_held, now)`` returns the seconds left (None when not held)
    and True in ``fired`` once the hold has lasted ``hold_s``."""

    def __init__(self, hold_s: float = config.EXIT_COMBO_HOLD_S):
        self.hold_s = hold_s
        self.since: Optional[float] = None
        self.fired = False

    def update(self, both_held: bool, now: float) -> Optional[float]:
        if not both_held:
            self.since, self.fired = None, False
            return None
        if self.since is None:
            self.since = now
        left = self.hold_s - (now - self.since)
        if left <= 0 and not self.fired:
            self.fired = True
        return max(0.0, left)


class GpioButtons:
    """Owns the gpiozero objects; keep a reference or they are garbage-collected."""

    def __init__(self, state: StateManager):
        self.state = state
        self._devices: List = []
        self._by_name: Dict[str, object] = {}
        self._stop = threading.Event()

    def start(self) -> None:
        from gpiozero import Button  # lazy: laptop never imports gpiozero

        for name, pin in config.BUTTON_PINS.items():
            etype = BUTTON_EVENTS[name]
            kwargs = dict(pull_up=None, active_state=config.BUTTON_ACTIVE_HIGH,
                          bounce_time=config.BUTTON_BOUNCE_S)
            if etype in _REPEATING:
                kwargs.update(hold_time=config.VOLUME_REPEAT_DELAY_S, hold_repeat=True)
            btn = Button(pin, **kwargs)
            btn.when_pressed = self._poster(etype, name, pin)
            if etype in _REPEATING:
                btn.when_held = self._poster(etype, name + "-hold", pin, quiet=True)
            self._devices.append(btn)
            self._by_name[name] = btn

        # TTP223 is push-pull and HIGH while touched.
        pet = Button(config.PET_PIN, pull_up=None, active_state=True,
                     bounce_time=config.BUTTON_BOUNCE_S)
        pet.when_pressed = self._poster(EventType.PET, "pet", config.PET_PIN)
        self._devices.append(pet)
        log.info("GPIO buttons ready (active_high=%s)", config.BUTTON_ACTIVE_HIGH)
        combo = [self._by_name[n] for n in config.EXIT_COMBO]
        threading.Thread(target=self._watch_exit_combo, name="exit-combo", daemon=True,
                         args=(lambda: all(b.is_pressed for b in combo),)).start()

    def _watch_exit_combo(self, both_held: Callable[[], bool]) -> None:
        """Poll the red + green buttons; a 3 s joint hold posts CLOSE."""
        combo, shown = ExitCombo(), 0.0
        while not self._stop.wait(0.05) and not self.state.stop_event.is_set():
            try:
                left = combo.update(both_held(), time.monotonic())
            except Exception as exc:  # a closed pin during shutdown
                log.debug("exit combo: %s", exc)
                return
            value = 0.0 if left is None else max(left, 0.01)
            if value != shown:
                self.state.set(exit_hold_left=value)
                shown = value
            if combo.fired:
                log.info("exit combo held (red + green) -> closing BMO")
                self.state.post_event(EventType.CLOSE, "combo")
                return

    def _poster(self, etype: EventType, source: str, pin: int, quiet: bool = False):
        def _cb(*_):
            if not quiet:  # one line per press: shows which cap is wired to which pin
                log.info("button %s pressed (GPIO%s) -> %s", source, pin, etype.name)
            self.state.post_event(etype, source)
        return _cb

    def close(self) -> None:
        self._stop.set()
        for d in self._devices:
            try:
                d.close()
            except Exception:
                pass
        self._devices.clear()
