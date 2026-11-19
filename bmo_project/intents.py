"""Tiny rule-based intent parsing for things BMO must handle without Claude.

These run on the STT transcript before (or instead of) the LLM call so the
important control phrases work reliably and fast: yes/no, "not now",
"bye BMO", "how do I look?" and emotion corrections like "I'm just tired".
"""
from __future__ import annotations

import re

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
