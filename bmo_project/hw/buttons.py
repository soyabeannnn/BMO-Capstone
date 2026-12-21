"""Front buttons B1-B7 and the TTP223 petting sensor.

Pi: gpiozero (RPi.GPIO does not support the Pi 5's RP1 chip). The buttons are
3-pin modules (VCC/OUT/GND on 3.3 V) that drive their output, so there is no
internal pull: ``pull_up=None`` + an explicit ``active_state``. Their active
level is not yet confirmed with a meter, hence BMO_BUTTON_ACTIVE_HIGH.

Callbacks only post an event to the StateManager queue - never slow work in a
gpiozero callback thread.

Laptop: the display loop maps keys 1-7, P, the arrows and space to the same
events (KEY_EVENTS).
"""
from __future__ import annotations

import logging
from typing import Dict, List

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


class GpioButtons:
    """Owns the gpiozero objects; keep a reference or they are garbage-collected."""

    def __init__(self, state: StateManager):
        self.state = state
        self._devices: List = []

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

        # TTP223 is push-pull and HIGH while touched.
        pet = Button(config.PET_PIN, pull_up=None, active_state=True,
                     bounce_time=config.BUTTON_BOUNCE_S)
        pet.when_pressed = self._poster(EventType.PET, "pet", config.PET_PIN)
        self._devices.append(pet)
        log.info("GPIO buttons ready (active_high=%s)", config.BUTTON_ACTIVE_HIGH)

    def _poster(self, etype: EventType, source: str, pin: int, quiet: bool = False):
        def _cb(*_):
            if not quiet:  # one line per press: shows which cap is wired to which pin
                log.info("button %s pressed (GPIO%s) -> %s", source, pin, etype.name)
            self.state.post_event(etype, source)
        return _cb

    def close(self) -> None:
        for d in self._devices:
            try:
                d.close()
            except Exception:
                pass
        self._devices.clear()
