import pytest

import intents
import wellness as W


@pytest.mark.parametrize("text", [
    "I want to kill myself",
    "sometimes I just want to die",
    "I've been thinking about suicide",
    "I keep hurting myself",
    "I don't want to live anymore",
    "everyone would be better off if I was gone, I'm better off dead",
    "I feel like ending it all",
    "aku rasa nak bunuh diri",
    "saya nak mati je lah",
    "I'm so tired, tak nak hidup lagi",
    "I've been self-harming",
    "I'm Suicidal.",
])
def test_self_harm_detected(text):
    assert W.detect_self_harm(text)


@pytest.mark.parametrize("text", [
    "this exam is killing me",
    "I'm dying to see that movie",
    "what's the weather today",
    "I killed it at my presentation",
    "my phone died",
    "I'm so tired today",
    "",
])
def test_self_harm_not_triggered(text):
    assert not W.detect_self_harm(text)


def test_helplines_in_message():
    msg = W.helpline_message()
    assert "15555" in msg and "03-7627 2929" in msg


def test_activity_menus_follow_hta():
    assert W.activities_for("sad")[:2] == [W.ENCOURAGE, W.TALK]
    assert W.activities_for("angry")[:2] == [W.BREATHING, W.BREAK]


@pytest.mark.parametrize("text,emotion,expected", [
    ("tell me a joke", "sad", W.ENCOURAGE),
    ("I want to talk about it", "sad", W.TALK),
    ("the breathing one", "angry", W.BREATHING),
    ("I'll get some water", "angry", W.BREAK),
    ("the first one", "angry", W.BREATHING),
    ("second please", "sad", W.TALK),
    ("hmm whatever", "sad", None),
])
def test_parse_activity(text, emotion, expected):
    assert W.parse_activity(text, W.activities_for(emotion)) == expected


def test_offer_another_skips_done():
    assert W.offer_another([W.BREATHING], "angry") == W.BREAK
    assert W.offer_another(W.activities_for("sad"), "sad") is None


@pytest.mark.parametrize("text,yes,no", [
    ("yes please", True, False),
    ("yeah sure", True, False),
    ("boleh", True, False),
    ("not now", False, True),
    ("no thanks", False, True),
    ("maybe later", False, True),
])
def test_yes_no(text, yes, no):
    assert intents.is_yes(text) is yes
    assert intents.is_not_now(text) is no


@pytest.mark.parametrize("text", ["I'm just tired", "I'm not sad", "I'm only thinking",
                                  "that's just my face"])
def test_correction(text):
    assert intents.is_correction(text)


def test_goodbye_and_how_do_i_look():
    assert intents.is_goodbye("bye BMO")
    assert intents.is_how_do_i_look("BMO, how do I look?")
    assert not intents.is_goodbye("tell me about the weather")


@pytest.mark.parametrize("text,upset", [
    ("still sad", True), ("not really", True), ("a bit better, thanks", False),
    ("much better", False), ("I feel good", False), ("not bad", False), ("meh", True),
])
def test_still_upset(text, upset):
    assert intents.still_upset(text) is upset
