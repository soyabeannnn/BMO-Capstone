"""Test the microphone and speech-to-text on their own: no Claude, no voice, no camera.

    python tools/stt_test.py

Uses BMO's own recorder and recognizer, so if this works, BMO can hear you too.
The recording is sent to the speech service to be turned into text; it is not saved.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from hw.audio_io import AudioIO, rms_int16  # noqa: E402
from voice_response import OfflineError, SpeechToText  # noqa: E402


def one_try(audio, stt) -> None:
    print("Checking background noise (stay quiet)...")
    audio.read16k(config.STT_SAMPLE_RATE // 4)  # drop the click when the mic opens
    noise = rms_int16(audio.read16k(config.STT_SAMPLE_RATE // 2))
    print(f"Say something! (background level {noise:.0f})")
    clip, _ = audio.record_utterance()
    audio.close_capture()
    if clip is None:
        print(f"Heard nothing. Speech must be louder than about {config.SPEECH_RMS_MIN:.0f}: "
              "move closer, or check the microphone in Windows sound settings.")
        return
    print(f"Recorded {len(clip) / config.STT_SAMPLE_RATE:.1f} s (level {rms_int16(clip):.0f})")
    t0 = time.perf_counter()
    try:
        text = stt.transcribe(clip)
    except OfflineError as exc:
        print(f"Service error: {exc}")
        return
    print(f"You said: {text}" if text else "Couldn't understand that",
          f"  [{time.perf_counter() - t0:.2f} s]")


def main() -> None:
    audio = AudioIO(state=None)
    stt = SpeechToText()
    print(f"Speech-to-text test (engine: {stt.engine})")
    try:
        while input("\nPress Enter to talk (q to quit): ").strip().lower() != "q":
            one_try(audio, stt)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        audio.close()


if __name__ == "__main__":
    main()
