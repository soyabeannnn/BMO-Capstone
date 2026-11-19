"""Pre-render BMO's fixed phrases (greeting, check-in, helplines, ...) to the
TTS cache so they play instantly and still work when the Pi is offline.

Run once while online (and again after changing any fixed line):
    python tools/prerender_phrases.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_response import FIXED_PHRASES, TextToSpeech  # noqa: E402

if __name__ == "__main__":
    tts = TextToSpeech()
    for i, text in enumerate(FIXED_PHRASES, 1):
        tts.synth(text, cache=True)
        print(f"[{i}/{len(FIXED_PHRASES)}] {text[:60]}")
    print("done")
