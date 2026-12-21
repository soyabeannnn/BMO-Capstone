"""BMO's threads must not reuse names threading.Thread keeps for itself.

Python 3.13 added ``Thread._handle``; VoiceAssistant had a method with that
name, so on the Pi (3.13) the voice thread crashed with "'_ThreadHandle'
object is not callable" while the laptop (3.11) was fine.
"""
import threading

import pytest

from emotion_detector import EmotionDetector
from metrics import MetricsThread
from voice_response import VoiceAssistant

# Underscore names some Python version uses inside Thread, so a clash is
# caught on any interpreter, not only the one running the tests.
KNOWN_THREAD_INTERNALS = {
    "_handle", "_os_thread_handle", "_started", "_tstate_lock", "_is_stopped",
    "_initialized", "_stderr", "_invoke_excepthook", "_target", "_args",
    "_kwargs", "_daemonic", "_ident", "_native_id", "_name", "_context",
}


@pytest.mark.parametrize("cls", [VoiceAssistant, EmotionDetector, MetricsThread])
def test_no_name_clash_with_thread(cls):
    own = {n for n in vars(cls) if n.startswith("_") and not n.startswith("__")}
    internal = KNOWN_THREAD_INTERNALS | set(vars(threading.Thread())) | set(vars(threading.Thread))
    assert not own & internal, f"{cls.__name__} overrides Thread internals: {own & internal}"
