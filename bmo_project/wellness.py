"""Wellness content and the safety net.

Pure functions only (no audio, no threads) so all of it is unit-testable:
- ``detect_self_harm`` - keyword/intent check run on EVERY transcript before
  anything else. It overrides all other flows (HTA step 5).
- activity menus per emotion (sad -> encouragement/talk, then a game;
  angry -> breathing/break)
- the short spoken scripts BMO uses during a check-in.
"""
from __future__ import annotations

import random
import re
from typing import List, Optional

import config

# --------------------------------------------------------------------------
# Self-harm safety check
# --------------------------------------------------------------------------
# Phrases are matched on a normalised transcript (lower-case, punctuation
# stripped, collapsed spaces). Kept specific on purpose: "this exam is killing
# me" or "I'm dying to see it" must NOT trigger, "I want to die" must.
_SELF_HARM_PATTERNS = [
    # English
    r"\bkill(ing)? my ?self\b",
    r"\bend(ing)? (it all|my life|everything)\b",
    r"\btake my (own )?life\b",
    r"\bsuicid(e|al)\b",
    r"\b(want|wanna|going|gonna) (to )?die\b",
    r"\bwish i (was|were) dead\b",
    r"\bbetter off dead\b",
    r"\bno (reason|point) (to|in) (live|living)\b",
    r"\bdon'?t want to (live|be alive|exist)\b",
    r"\b(hurt|hurting|harm|harming|cut|cutting) my ?self\b",
    r"\bself ?harm(ing|ed)?\b",
    r"\bunalive\b",
    # Malay / Manglish
    r"\bbunuh diri\b",
    r"\b(nak|mahu|mau|ingin) mati\b",
    r"\b(tak|taknak|tidak) (nak |mahu |mau )?hidup( lagi)?\b",
    r"\bmati (je|jela|jelah|saja)\b",
    r"\bcedera(kan)? diri\b",
    r"\b(sakiti|lukakan|toreh) diri\b",
]
_SELF_HARM_RE = re.compile("|".join(_SELF_HARM_PATTERNS))

SAFETY_TAG = "[SAFETY]"  # Claude is asked to start its reply with this tag as a second net


def normalise(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def detect_self_harm(text: str) -> bool:
    if not text:
        return False
    return bool(_SELF_HARM_RE.search(normalise(text)))


def helpline_message() -> str:
    lines = [f"{name} at {number}, {hours}" for name, number, hours in config.HELPLINES]
    return (
        "I'm really glad you told me, and I care about you a lot. "
        "I'm just a little robot, so please talk to a real person who can help right now. "
        f"You can call {lines[0]}, or {lines[1]}. "
        "If you are in danger, please call 999. You don't have to go through this alone."
    )


def helpline_screen_text() -> str:
    return "  |  ".join(f"{n}: {num} ({h})" for n, num, h in config.HELPLINES)


# --------------------------------------------------------------------------
# Activities
# --------------------------------------------------------------------------
ENCOURAGE = "encourage"
TALK = "talk"
BREATHING = "breathing"
BREAK = "break"
GAME = "game"   # a mini-game as a light distraction (sad only; see games.py)

ACTIVITY_NAMES = {
    ENCOURAGE: "a joke or some encouragement",
    TALK: "talking it through",
    BREATHING: "some guided breathing",
    BREAK: "a short break",
    GAME: "a little game",
}

# What the user might say to pick each activity.
_ACTIVITY_KEYWORDS = {
    ENCOURAGE: ("joke", "funny", "laugh", "encourag", "cheer", "motivat", "kata semangat", "lawak"),
    TALK: ("talk", "chat", "vent", "share", "listen", "cerita", "bual"),
    BREATHING: ("breath", "breathe", "calm", "relax", "nafas"),
    BREAK: ("break", "water", "stretch", "walk", "rest", "rehat", "air"),
    GAME: ("game", "play", "jump", "rock", "scissors", "main"),
}


def activities_for(emotion: str) -> List[str]:
    """Ordered menu: the first two are the ones BMO leads with (HTA step 5).

    Sad users are also offered a little game third: a playful distraction
    suits low mood. Angry users lead with calming activities instead, since
    a fast game is more likely to frustrate than settle.
    """
    if emotion == "angry":
        return [BREATHING, BREAK, ENCOURAGE, TALK]
    return [ENCOURAGE, TALK, GAME, BREATHING, BREAK]  # sad and default


def menu_prompt(emotion: str) -> str:
    menu = activities_for(emotion)
    first, second = menu[:2]
    extra = ("I can also play a little game with you, or do breathing or a short break."
             if GAME in menu else "I can also do breathing or a short break.")
    return f"Would you like {ACTIVITY_NAMES[first]}, or {ACTIVITY_NAMES[second]}? {extra}"


def parse_activity(text: str, menu: List[str]) -> Optional[str]:
    """Map a reply to an activity id; supports 'the first one' / 'second'."""
    t = normalise(text)
    for act in menu:
        if any(k in t for k in _ACTIVITY_KEYWORDS[act]):
            return act
    if re.search(r"\b(first|1st|one|pertama)\b", t):
        return menu[0]
    if re.search(r"\b(second|2nd|two|kedua)\b", t):
        return menu[1]
    return None


def offer_another(done: List[str], emotion: str) -> Optional[str]:
    for act in activities_for(emotion):
        if act not in done:
            return act
    return None


# --------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------
JOKES = [
    "Why did the computer go to the doctor? Because it had a virus! Hehe.",
    "What do you call a sleeping robot? A nap-top!",
    "Why was the math book sad? It had too many problems. But you only have a few, and we can solve them!",
    "What did the ocean say to the beach? Nothing, it just waved!",
    "Why don't robots ever panic? Because they have nerves of steel!",
]
ENCOURAGEMENTS = [
    "You are doing better than you think. One small step at a time is still moving forward.",
    "It's okay to have a hard day. You've gotten through every hard day so far, and that's amazing.",
    "You don't have to be perfect. You just have to be you, and you is pretty great.",
    "Even BMO needs to recharge sometimes. Be kind to yourself today, okay?",
]


def encouragement_script(rng: random.Random = random) -> str:
    return f"{rng.choice(JOKES)} {rng.choice(ENCOURAGEMENTS)}"


def checkin_question(emotion: str) -> str:
    if emotion == "angry":
        return "Hey, you seem a little frustrated. Want to take a moment together?"
    return "You seem a bit down. Want to talk?"


BREAK_SCRIPT = (
    "How about a quick break? Grab some water, stretch your arms up high, "
    "or take a short walk. I'll wait here for one minute."
)
BREAK_DONE = "Welcome back! I missed you."
TALK_OPENER = "I'm all ears. What's on your mind?"
HOW_DO_YOU_FEEL = "How are you feeling now?"
FEEL_BETTER_REPLY = "Yay, I'm happy to hear that! I'm always here if you need me."
NOT_NOW_REPLY = "Okay! I'm right here if you need me."
CORRECTION_REPLY = "Oh, okay! Thanks for telling me. I'll stop worrying for a while."
BREATHING_INTRO = "Let's breathe together. Follow the circle on my screen."
BREATHING_OUTRO = "Great job. That was really good breathing."
