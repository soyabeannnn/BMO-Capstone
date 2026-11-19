"""Thread-safe shared state for BMO.

Every thread (display, emotion, voice, gpio, metrics) talks to the others only
through this object: a lock-protected set of fields, two event queues and one
shared ``stop_event``. Time is injectable (``clock``) so the cooldown and
persistence rules from the HTA can be unit-tested without sleeping.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import config

log = logging.getLogger(__name__)

MODES = (
    "loading", "idle", "listening", "thinking", "talking", "breathing",
    "checkin", "showing_emotion", "closing", "error",
)


class EventType(str, Enum):
    TALK = "talk"                  # B1 or wake word
    SHOW_EMOTION = "show_emotion"  # B2
    WELLNESS = "wellness"          # B3
    TOGGLE_FACE = "toggle_face"    # B4
    VOLUME_UP = "volume_up"        # B5
    VOLUME_DOWN = "volume_down"    # B6
    MUTE = "mute"                  # B7
    PET = "pet"                    # TTP223
    CLOSE = "close"


# Events the voice thread must handle (they speak / listen). Everything else is
# instant and handled on the main thread.
VOICE_EVENTS = {EventType.TALK, EventType.SHOW_EMOTION, EventType.WELLNESS, EventType.PET}


@dataclass(frozen=True)
class Event:
    type: EventType
    t: float
    source: str = ""


@dataclass
class Snapshot:
    """Immutable-ish copy handed to the renderer each frame."""
    mode: str = "loading"
    emotion: str = "neutral"
    face_present: bool = False
    muted: bool = False
    volume: int = config.DEFAULT_VOLUME
    face_enabled: bool = True
    online: bool = True
    camera_ok: bool = True
    mouth_level: float = 0.0
    caption: str = ""
    caption_until: float = 0.0
    overlay_text: str = ""
    volume_shown_until: float = 0.0
    pet_until: float = 0.0
    followup_until: float = 0.0
    breathing_started: float = 0.0
    show_emotion_started: float = 0.0
    wake_word_active: bool = False
    battery: Optional[float] = None
    emotion_fps: float = 0.0
    display_fps: float = 0.0
    now: float = 0.0


@dataclass
class _State(Snapshot):
    last_face_seen: float = 0.0
    negative_since: Optional[float] = None
    negative_label: Optional[str] = None
    checkin_blocked_until: float = 0.0
    last_pet: float = -1e9
    conversation: list = field(default_factory=list)


class StateManager:
    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 settings_file: Optional[Path] = None):
        self.clock = clock
        self._lock = threading.RLock()
        self._s = _State()
        self.events: "queue.Queue[Event]" = queue.Queue()        # from gpio/keyboard
        self.voice_events: "queue.Queue[Event]" = queue.Queue()  # for voice thread
        self.stop_event = threading.Event()
        self._settings_file = settings_file
        self._load_settings()

    # ------------------------------------------------------------------ misc
    def snapshot(self) -> Snapshot:
        with self._lock:
            fields = {k: getattr(self._s, k) for k in Snapshot.__dataclass_fields__}
            fields["now"] = self.clock()
            return Snapshot(**fields)

    def post_event(self, etype: EventType, source: str = "") -> None:
        """Safe to call from gpiozero callbacks: never blocks."""
        self.events.put(Event(etype, self.clock(), source))

    def route_events(self) -> bool:
        """Drain input events (called by the main loop every frame).

        Instant controls (face toggle, volume, mute) are applied right here so
        they work even while BMO is busy talking; anything that needs the
        speaker/mic is forwarded to the voice thread. Returns True if a close
        was requested.
        """
        close = False
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                return close
            if ev.type in VOICE_EVENTS:
                if ev.type == EventType.PET and not self.register_pet():
                    continue  # rate-limited
                self.voice_events.put(ev)
            elif ev.type == EventType.TOGGLE_FACE:
                self.toggle_face()
            elif ev.type == EventType.VOLUME_UP:
                self.change_volume(config.VOLUME_STEP)
            elif ev.type == EventType.VOLUME_DOWN:
                self.change_volume(-config.VOLUME_STEP)
            elif ev.type == EventType.MUTE:
                log.info("muted=%s", self.toggle_mute())
            elif ev.type == EventType.CLOSE:
                close = True

    def set(self, **kwargs) -> None:
        """Set simple display-only fields (camera_ok, online, battery, fps...)."""
        with self._lock:
            for k, v in kwargs.items():
                if not hasattr(self._s, k):
                    raise AttributeError(k)
                setattr(self._s, k, v)

    def get(self, name: str):
        with self._lock:
            return getattr(self._s, name)

    @property
    def mode(self) -> str:
        with self._lock:
            return self._s.mode

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        with self._lock:
            if self._s.mode == "closing":
                return  # closing is terminal
            if mode != self._s.mode:
                log.debug("mode %s -> %s", self._s.mode, mode)
            self._s.mode = mode
            if mode == "breathing":
                self._s.breathing_started = self.clock()
            elif mode == "showing_emotion":
                self._s.show_emotion_started = self.clock()
            if mode != "talking":
                self._s.mouth_level = 0.0

    def say_caption(self, text: str, seconds: float = 6.0) -> None:
        with self._lock:
            self._s.caption = text
            self._s.caption_until = self.clock() + seconds

    # --------------------------------------------------------------- emotion
    def update_emotion(self, label: Optional[str], face_present: bool) -> None:
        """Called by the emotion thread with the *smoothed* label.

        - No face for > NO_FACE_NEUTRAL_S -> neutral (HTA step 4).
        - Tracks when sad/angry started so the 30 s check-in rule can fire.
        """
        now = self.clock()
        with self._lock:
            s = self._s
            s.face_present = face_present
            if face_present:
                s.last_face_seen = now
                if label:
                    s.emotion = label
            elif now - s.last_face_seen > config.NO_FACE_NEUTRAL_S:
                s.emotion = "neutral"

            if s.emotion in config.NEGATIVE_EMOTIONS:
                # sad -> angry counts as one continuous negative stretch
                if s.negative_since is None:
                    s.negative_since = now
                s.negative_label = s.emotion
            else:
                s.negative_since = None
                s.negative_label = None

    @property
    def emotion(self) -> str:
        with self._lock:
            return self._s.emotion

    def should_check_in(self) -> bool:
        """True when sad/angry has persisted > CHECKIN_AFTER_S and no cooldown.

        Only fires from idle (never interrupts a conversation) and not while
        muted (BMO could neither speak nor hear the answer).
        """
        now = self.clock()
        with self._lock:
            s = self._s
            return (
                s.negative_since is not None
                and now - s.negative_since > config.CHECKIN_AFTER_S
                and now >= s.checkin_blocked_until
                and s.mode == "idle"
                and not s.muted
            )

    def block_checkins(self, seconds: float) -> None:
        with self._lock:
            self._s.checkin_blocked_until = max(self._s.checkin_blocked_until,
                                                self.clock() + seconds)
            self._s.negative_since = None  # require a fresh 30 s afterwards

    def checkins_blocked(self) -> bool:
        with self._lock:
            return self.clock() < self._s.checkin_blocked_until

    # ------------------------------------------------------------- follow-up
    def start_followup(self, seconds: float = config.FOLLOWUP_WINDOW_S) -> None:
        with self._lock:
            self._s.followup_until = self.clock() + seconds

    def end_followup(self) -> None:
        with self._lock:
            self._s.followup_until = 0.0

    def in_followup(self) -> bool:
        with self._lock:
            return self.clock() < self._s.followup_until

    # ----------------------------------------------------------- controls
    @property
    def muted(self) -> bool:
        with self._lock:
            return self._s.muted

    def toggle_mute(self) -> bool:
        with self._lock:
            self._s.muted = not self._s.muted
            return self._s.muted

    def toggle_face(self) -> bool:
        with self._lock:
            self._s.face_enabled = not self._s.face_enabled
            return self._s.face_enabled

    @property
    def volume(self) -> int:
        with self._lock:
            return self._s.volume

    def change_volume(self, delta: int) -> int:
        with self._lock:
            self._s.volume = max(0, min(100, self._s.volume + delta))
            self._s.volume_shown_until = self.clock() + 1.5
            vol = self._s.volume
        self._save_settings()
        return vol

    def register_pet(self) -> bool:
        """Rate-limited petting: returns True if BMO should react."""
        now = self.clock()
        with self._lock:
            if now - self._s.last_pet < config.PET_COOLDOWN_S:
                return False
            self._s.last_pet = now
            self._s.pet_until = now + config.PET_FACE_S
            return True

    def set_mouth_level(self, level: float) -> None:
        with self._lock:
            self._s.mouth_level = level

    # ---------------------------------------------------------- conversation
    def add_turn(self, role: str, text: str) -> None:
        with self._lock:
            self._s.conversation.append({"role": role, "content": text})
            keep = config.CONVERSATION_TURNS_KEPT * 2
            if len(self._s.conversation) > keep:
                self._s.conversation = self._s.conversation[-keep:]

    def conversation(self) -> list:
        with self._lock:
            return [dict(m) for m in self._s.conversation]

    def clear_conversation(self) -> None:
        with self._lock:
            self._s.conversation = []

    # -------------------------------------------------------------- settings
    def _load_settings(self) -> None:
        if not self._settings_file or not Path(self._settings_file).exists():
            return
        try:
            data = json.loads(Path(self._settings_file).read_text())
            self._s.volume = int(max(0, min(100, data.get("volume", self._s.volume))))
        except Exception as exc:  # corrupt file must never stop BMO starting
            log.warning("could not read settings: %s", exc)

    def _save_settings(self) -> None:
        if not self._settings_file:
            return
        try:
            path = Path(self._settings_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"volume": self.volume}))
        except Exception as exc:
            log.warning("could not save settings: %s", exc)
