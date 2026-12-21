"""Keeps BMO's Claude API spend safe and visible.

Normal use is cheap (Claude Haiku 5.5, ~150-token spoken replies). What burns
credits is a bug or a situation that calls the API over and over - e.g. a TV
in the background keeping the 8 s follow-up window alive all night. So:

- ``CallBudget``: hard caps per day and per hour, checked *before* every call
  and saved to disk, so restarting BMO does not reset them.
- ``MockBrain``: canned replies with no network at all (``BMO_MOCK_LLM=1``),
  for working on the camera / display / audio without spending anything.
- ``cost_usd``: turns a response's token usage into dollars for
  logs/llm_usage.csv (cost per reply is also useful data for the report).

The per-conversation reply limit (config.MAX_FOLLOWUP_REPLIES) lives in
voice_response.converse().
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import config

log = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    """The daily or hourly Claude call cap is used up."""


class CallBudget:
    """At most ``daily`` calls per local calendar day and ``hourly`` calls in
    any rolling hour. ``take()`` reserves one call or raises BudgetExceeded.
    A call is counted even if it later fails: the cap is a safety net, so it
    errs on the side of spending less."""

    def __init__(self, daily: int, hourly: int, path: Optional[Path] = None,
                 clock: Callable[[], float] = time.time):
        self.daily, self.hourly = daily, hourly
        self.path = Path(path) if path else None
        self.clock = clock
        self._lock = threading.Lock()
        self._day = ""
        self._count = 0
        self._recent: List[float] = []  # call times in the last hour
        self._load()

    def _today(self, now: float) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(now))

    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._day = str(data.get("day", ""))
            self._count = int(data.get("count", 0))
            self._recent = [float(t) for t in data.get("recent", [])]
        except (ValueError, OSError):
            log.warning("could not read %s - starting a fresh count", self.path)

    def _save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"day": self._day, "count": self._count,
                                             "recent": self._recent}), encoding="utf-8")
        except OSError:
            log.warning("could not save %s", self.path)

    def _roll(self, now: float) -> None:
        today = self._today(now)
        if today != self._day:
            self._day, self._count = today, 0
        self._recent = [t for t in self._recent if now - t < 3600]

    @property
    def used_today(self) -> int:
        with self._lock:
            self._roll(self.clock())
            return self._count

    def take(self) -> int:
        """Reserve one call. Returns how many calls were used today (this one
        included). Raises BudgetExceeded when a cap is reached."""
        with self._lock:
            now = self.clock()
            self._roll(now)
            if self._count >= self.daily:
                raise BudgetExceeded(f"daily cap of {self.daily} Claude calls reached")
            if len(self._recent) >= self.hourly:
                raise BudgetExceeded(f"hourly cap of {self.hourly} Claude calls reached")
            self._count += 1
            self._recent.append(now)
            self._save()
            return self._count


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    """Estimated cost of one call, or None for a model with no price listed."""
    price = config.LLM_PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


class MockBrain:
    """Stands in for Claude during development: no network, no cost.
    Same ``reply()`` signature as voice_response.Brain."""

    REPLIES = [
        "BMO is in practice mode, so this is a pretend answer!",
        "Beep boop! Mock BMO heard you loud and clear.",
        "That sounds interesting! Tell BMO more.",
    ]

    def __init__(self):
        self.calls = 0

    def reply(self, text: str, emotion: str, mode: str, history: list,
              facts: str = "") -> Tuple[str, bool]:
        self.calls += 1
        return self.REPLIES[(self.calls - 1) % len(self.REPLIES)], False
