"""Tiny rule-based intent parsing for things BMO must handle without Claude.

These run on the STT transcript before (or instead of) the LLM call so the
important control phrases work reliably and fast: yes/no, "not now",
"bye BMO", "how do I look?", emotion corrections like "I'm just tired" and
game requests ("let's play rock paper scissors").
"""
from __future__ import annotations

import re
from typing import Optional

from wellness import normalise

_YES = r"\b(yes|yeah|yep|yup|sure|ok|okay|alright|please|ya|boleh|ok lah|okay lah|why not|i guess)\b"
_NO = r"\b(no|nope|nah|not now|not really|later|tak|tak nak|taknak|maybe later|leave me|i'm ok|i'm okay|i'm fine|no thanks)\b"


def is_not_now(text: str) -> bool:
    t = normalise(text)
    return bool(re.search(_NO, t)) and not re.search(r"\b(not bad)\b", t)


def is_yes(text: str) -> bool:
    t = normalise(text)
    if is_not_now(t):
        return False
    return bool(re.search(_YES, t))


def is_goodbye(text: str) -> bool:
    t = normalise(text)
    return bool(re.search(r"\b(bye|goodbye|good bye|see you|see ya|that's all|thats all|stop listening)\b", t))


def is_how_do_i_look(text: str) -> bool:
    t = normalise(text)
    return bool(re.search(
        r"how do i look|what('s| is) my (emotion|mood|face)|how am i feeling|what do i look like|what emotion", t))


def is_correction(text: str) -> bool:
    """User says BMO read them wrong -> no check-ins for 10 minutes."""
    t = normalise(text)
    return bool(re.search(
        r"\bi'?m (just|only) (tired|sleepy|thinking|focus(ed|ing)|busy|concentrating)\b"
        r"|\bi'?m not (sad|angry|mad|upset|down)\b"
        r"|\bjust tired\b|\bnot (sad|angry|upset)\b|\bthat'?s just my face\b"
        r"|\bi'?m (fine|ok|okay|good)( really| actually)?\b",
        t))


_STILL_UPSET = (r"\b(still|not (great|good|better|really)|bad|worse|sad|angry|upset|"
                r"meh|same|no|nope|tak)\b")
_BETTER = r"\b(better|good|great|fine|okay|ok|happy|calm|thanks|thank you|nice|lega)\b"


def still_upset(text: str) -> bool:
    t = normalise(text)
    if re.search(r"\b(a bit|little|much|lot) better\b|\bfeel(ing)? better\b|\bnot bad\b", t):
        return False
    if re.search(_STILL_UPSET, t):
        return True
    return not re.search(_BETTER, t)


# --------------------------------------------------------------------------
# Games
# --------------------------------------------------------------------------
_RPS = r"rock,? paper|paper,? scissors?|\brps\b|batu,? kertas|kertas,? gunting"
# The jump game needs a game-ish word too, so "tell me about dinosaurs" stays a chat.
_RUNNER = (r"\bbmo jump\b|\b(jump(ing)?|dino(saur)?|runner|running) game\b"
           r"|\bplay (the )?(jump(ing)?|dino(saur)?)\b")
_ANY_GAME = (r"\b(play|main|start)\b.*\bgames?\b|\bgames?\b.*\b(play|main)\b"
             r"|\b(wanna|want to|let'?s) play\b|\bjom main\b")
_STOP_GAME = r"\b(stop|quit|end|exit|enough|i'?m done|berhenti|dah)\b"


def game_request(text: str) -> Optional[str]:
    """'runner', 'rps', 'any' (the user wants *a* game) or None."""
    t = normalise(text)
    if re.search(_RPS, t):
        return "rps"
    if re.search(_RUNNER, t):
        return "runner"
    if re.search(_ANY_GAME, t):
        return "any"
    return None


def is_stop_game(text: str) -> bool:
    t = normalise(text)
    return bool(re.search(_STOP_GAME, t)) or is_goodbye(t)


_WEATHER = (r"\b(weather|forecast|rain|raining|rainy|umbrella|sunny|cloudy|thunder|storm|"
            r"temperature|how hot|how cold|cuaca|hujan|panas)\b")


def is_weather(text: str) -> bool:
    """A weather question: BMO fetches a real forecast for Claude (live_info.py)."""
    t = normalise(text)
    return bool(re.search(_WEATHER, t))


# "weather in KL tomorrow" -> "kuala lumpur". Time words after in/at/for are
# not places ("rain in the morning", "forecast for tomorrow").
_PLACE_ALIASES = {"kl": "kuala lumpur", "pj": "petaling jaya", "jb": "johor bahru",
                  "kk": "kota kinabalu", "uk": "united kingdom"}
_TIME_WORDS = (r"today|tonight|tomorrow|now|right now|currently|later|soon|please|bmo|"
               r"this \w+|next \w+|the (?:next|coming|morning|afternoon|evening|night|week|weekend)\b.*|"
               r"(?:on )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|morning|afternoon|evening|"
               r"night|weekend|week|like|be like|going to be|is|esok|hari ini|sekarang|malam ini|lusa")
_NOT_A_PLACE = re.compile(
    r"^(?:an?|the|my|our|your|his|her|their|here|there|me|us|this|that|it|\d+|one|two|three|"
    r"few|some|general|case|class|school|work|campus|town|outside)\b")


def weather_place(text: str) -> str:
    """The place named in a weather question, or "" for BMO's home location."""
    t = re.sub(r"[^\w\s'-]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    start = re.search(_WEATHER, t)
    if not start:
        return ""
    for m in re.finditer(r"\b(?:in|at|for|di|kat|dekat)\s+(?=(.+)$)", t[start.end():]):
        place = m.group(1)
        # drop a second clause, then time words from the end: "penang tomorrow morning"
        place = re.split(r"\b(?:in|at|for|on|and|or|because|so|if|when)\b", place)[0].strip()
        while True:
            shorter = re.sub(rf"(?:^|\s)(?:{_TIME_WORDS})$", "", place).strip()
            if shorter == place:
                break
            place = shorter
        if place and not _NOT_A_PLACE.match(place) and len(place.split()) <= 4:
            return _PLACE_ALIASES.get(place, place)
    return ""
