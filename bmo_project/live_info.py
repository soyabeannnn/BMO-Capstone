"""Live facts Claude can't know on its own: today's date/time and the weather.

Claude only knows its training data, so "what's the weather tomorrow?" or
"what day is it?" would get a guess. BMO adds the facts to the prompt instead:

- the local date and time, on every call (~20 tokens);
- for weather questions, a 3-day forecast from Open-Meteo (open-meteo.com):
  free, no API key, no account, so it adds no cost. It is for BMO's home
  location, or for a place the user names. Only that place is sent - nothing
  else the user said.

The home forecast is fetched in the background (at start-up and whenever a
conversation starts) and kept for 15 minutes, because waiting for it added
about 1 s to the reply.

Claude's own web search tool could answer any live question, but at about
US$10 per 1,000 searches it would cost ~100x a normal BMO reply.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time
import urllib.parse
import urllib.request
from typing import Dict, Optional, Tuple

import config
import intents

log = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

_cache: Dict[str, Tuple[float, str]] = {}   # place ("" = home) -> (time fetched, summary)
_lock = threading.Lock()  # a question that arrives mid-prefetch waits for it, not fetches twice

# WMO weather codes (Open-Meteo docs) -> words BMO can say
WMO_WORDS = {
    0: "clear skies", 1: "mostly clear", 2: "partly cloudy", 3: "cloudy",
    45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "heavy showers", 85: "snow showers", 86: "snow showers", 95: "thunderstorms",
    96: "thunderstorms with hail", 99: "thunderstorms with hail",
}


def now_text(now: Optional[dt.datetime] = None) -> str:
    """e.g. 'Saturday 19 December 2026, 5:10 pm'."""
    now = now or dt.datetime.now()
    hour = now.hour % 12 or 12
    ampm = "am" if now.hour < 12 else "pm"
    return f"{now:%A} {now.day} {now:%B %Y}, {hour}:{now:%M} {ampm}"


def _words(code) -> str:
    try:
        return WMO_WORDS.get(int(code), "mixed weather")
    except (TypeError, ValueError):
        return "mixed weather"


def summarise_forecast(data: dict, place: str) -> str:
    """Open-Meteo JSON -> a short plain-English summary for the prompt."""
    lines = []
    cur = data.get("current") or {}
    if "temperature_2m" in cur:
        lines.append(f"Right now in {place}: {round(cur['temperature_2m'])} C, "
                     f"{_words(cur.get('weather_code'))}.")
    daily = data.get("daily") or {}
    labels = ["Today", "Tomorrow", "The day after tomorrow"]
    days = daily.get("time") or []
    for i, day in enumerate(days[:3]):
        try:
            lo = round(daily["temperature_2m_min"][i])
            hi = round(daily["temperature_2m_max"][i])
            rain = daily.get("precipitation_probability_max", [None] * 3)[i]
            code = daily.get("weather_code", [None] * 3)[i]
        except (KeyError, IndexError, TypeError):
            continue
        label = labels[i] if i < len(labels) else day
        chance = f", {rain}% chance of rain" if rain is not None else ""
        lines.append(f"{label} ({day}): {lo} to {hi} C, {_words(code)}{chance}.")
    return " ".join(lines)


class PlaceNotFound(LookupError):
    """The place the user named isn't on the map (often a misheard name)."""


def _get_json(url: str, params: dict, timeout: float) -> dict:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def pick_place(results: list) -> Optional[dict]:
    """Best match for a spoken name: the most populated one, with BMO's own
    country counted 10x, so "Subang" is the one in Selangor (not Indonesia)
    but "London" is still the one in England."""
    def score(r: dict) -> float:
        home = r.get("country_code") == config.WEATHER_COUNTRY
        return ((r.get("population") or 0) + 1) * (10 if home else 1)
    return max(results, key=score) if results else None


def _locate(place: str, timeout: float) -> Tuple[float, float, str]:
    data = _get_json(GEOCODE_URL, {"name": place, "count": 10, "language": "en",
                                   "format": "json"}, timeout)
    best = pick_place(data.get("results") or [])
    if best is None:
        raise PlaceNotFound(place)
    parts = [best["name"], best.get("admin1"), best.get("country")]
    label = ", ".join(dict.fromkeys(p for p in parts if p))
    return best["latitude"], best["longitude"], label


def weather_facts(place: str = "", timeout: float = 3.0) -> Optional[str]:
    """The forecast as text, or None if it couldn't be fetched. ``place``: ""
    = BMO's home. Raises PlaceNotFound for a name that isn't on the map."""
    with _lock:
        hit = _cache.get(place)
        if hit and time.monotonic() - hit[0] < config.WEATHER_CACHE_S:
            return hit[1]
        try:
            if place:
                lat, lon, label = _locate(place, timeout)
            else:
                lat, lon, label = config.WEATHER_LAT, config.WEATHER_LON, config.WEATHER_PLACE
            data = _get_json(OPEN_METEO_URL, {
                "latitude": lat, "longitude": lon,
                "current": "temperature_2m,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                         "precipitation_probability_max",
                "timezone": "auto", "forecast_days": 3,
            }, timeout)
            text = summarise_forecast(data, label)
        except PlaceNotFound:
            raise
        except Exception as exc:  # offline, slow, or the service changed
            log.warning("weather lookup failed: %s", exc)
            return None
        if text:
            _cache[place] = (time.monotonic(), text)
        return text or None


def prefetch() -> None:
    """Fetch the home forecast in the background so a question needn't wait."""
    threading.Thread(target=weather_facts, name="weather", daemon=True).start()


def weather_prompt(question: str) -> str:
    """What to tell Claude about the weather for this question."""
    place = intents.weather_place(question)
    try:
        forecast = weather_facts(place)
    except PlaceNotFound:
        return (f"The user asked about the weather in '{place}', but you couldn't find that "
                "place. You may have misheard: ask them to say the place again.")
    if not forecast:
        return "You tried to check the weather but couldn't get it right now - say so."
    return f"Live weather forecast (use it to answer, and name the place): {forecast}"
