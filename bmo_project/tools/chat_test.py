"""Talk to BMO by typing: tests Claude, the "Hey BMO" flow and the emotion
check-ins without a microphone, speech-to-text or the wake-word model.

Only the microphone is swapped for the keyboard. Everything else is BMO's
real code (voice_response.VoiceAssistant): the wake phrase, the self-harm
check, the Claude call (with its caps and logs/llm_usage.csv), the 8 s
follow-up window, the 20 s sad/angry check-in rule, the activity menu and the
cooldowns. Replies are printed and, by default, spoken with BMO's voice.

    python tools/chat_test.py            # real Claude (needs ANTHROPIC_API_KEY in .env)
    python tools/chat_test.py --mock     # canned replies, no API calls
    python tools/chat_test.py --camera   # read your real face with the webcam
    python tools/chat_test.py --quiet    # print only, don't speak

Type /help inside for the commands.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("BMO_HW", "laptop")

import config  # noqa: E402
import llm_guard  # noqa: E402
import voice_response as V  # noqa: E402
from state_manager import StateManager  # noqa: E402

WAKE_RE = re.compile(r"^\s*(hey|hi|okay|ok)[\s,]+(bmo|b-mo|beemo|bimo|b\.m\.o\.?)\b[\s,.!?]*",
                     re.IGNORECASE)
EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted")

HELP = """
How BMO works here (same as the real thing):
  hey bmo                    wake BMO (chime), then type your question
  hey bmo, <question>        wake + ask in one go
  (empty line)               stay silent: ends the follow-up window / skips a question
  While BMO is idle it ignores anything without "hey bmo", just like the real wake word.

Pretend camera (simulated face):
  /face sad                  the camera now reads "sad" (also happy, angry, neutral, ...)
  /wait 21                   let 21 s pass; if sad/angry has lasted > 20 s BMO checks in
  /status                    emotion, how long it has lasted, cooldowns, calls used today

Buttons:
  /b2                        "how do I look?" (show emotion)
  /b3                        wellness tip: straight to the activity menu
  /quit                      exit
"""


class Clock:
    """Real time plus a skip-ahead offset, so /wait can fake the 20 s rule."""

    def __init__(self):
        self.offset = 0.0

    def __call__(self) -> float:
        return time.monotonic() + self.offset


class Quit(Exception):
    pass


class TypedBMO(V.VoiceAssistant):
    """VoiceAssistant with the keyboard as its microphone."""

    def __init__(self, state, speak: bool, **kw):
        audio = None
        tts = None
        if speak:
            try:
                from hw.audio_io import AudioIO
                audio = AudioIO(state, state.stop_event)
            except Exception as exc:  # no sound device: carry on silently
                print(f"(can't open audio, printing only: {exc})")
                speak = False
        super().__init__(state, audio or _NoAudio(), wake=None, stt=object(),
                         tts=tts if speak else _NoTTS(), **kw)
        self.speak = speak
        self.on_command = None  # set by the REPL: handles /commands typed mid-conversation

    # --- keyboard in place of the microphone ---------------------------------
    def listen(self, start_timeout: float):
        self.state.set_mode("listening")
        while True:
            try:
                text = input("  you> ").strip()
            except EOFError:
                raise Quit()
            if text.startswith("/"):
                if self.on_command is not None:
                    self.on_command(text)
                continue
            break
        if not text:
            print("  (silence)")
            return None
        now = time.perf_counter()
        return V.Turn(text, now, now, 0.0, 0.0)

    def say(self, text, cache=False, mode="talking", caption=None, caption_s=6.0):
        print(f"  BMO: {text}")
        if not self.speak:
            self.state.say_caption(caption or text, caption_s)
            return 0.0, time.perf_counter()
        return super().say(text, cache=cache, mode=mode, caption=caption, caption_s=caption_s)

    def chime(self) -> None:
        print("  *chime* (BMO is listening)")
        if self.speak:
            super().chime()

    def play_game(self, kind, trigger):
        print("  (games need the screen: run `python bmo_main.py` to play them)")

    def short_break(self):
        print(f"  (break timer shortened to 10 s for this test; the real one is "
              f"{config.BREAK_SECONDS} s)")
        real = config.BREAK_SECONDS
        config.BREAK_SECONDS = 10
        try:
            super().short_break()
        finally:
            config.BREAK_SECONDS = real


class _NoTTS:
    def synth(self, text, cache=False):
        raise V.OfflineError("printing only")


class _NoAudio:
    def prepare_playback(self):
        pass

    def play(self, *a, **k):
        return None

    def play_wav(self, *a, **k):
        return None

    def close(self):
        pass


def why_no_checkin(state: StateManager) -> str:
    """Plain-English reason BMO isn't checking in yet ('' if it will)."""
    if state.should_check_in():
        return ""
    snap = state.snapshot()
    now = state.clock()
    if snap.emotion not in config.NEGATIVE_EMOTIONS:
        return (f"  (the camera reads '{snap.emotion}' - BMO only checks in for sad or angry)")
    neg = state.get("negative_since")
    if neg is not None and now - neg <= config.CHECKIN_AFTER_S:
        return (f"  ({snap.emotion} for {now - neg:.0f} s so far - BMO checks in after "
                f"{config.CHECKIN_AFTER_S:.0f} s. Try /wait {config.CHECKIN_AFTER_S + 1:.0f})")
    blocked = state.get("checkin_blocked_until") - now
    if blocked > 0:
        return (f"  (check-ins are paused for {blocked / 60:.1f} more min - that happens after a "
                f"check-in, 'not now', or 'I'm just tired'. /wait {int(blocked + config.CHECKIN_AFTER_S) + 1} skips ahead)")
    if snap.mode != "idle":
        return ("  (BMO won't interrupt a conversation - it checks in once this chat ends.\n"
                "   Press Enter on an empty line to finish the chat, like going quiet for 8 s.)")
    return ""


def status(state: StateManager, bmo: TypedBMO) -> str:
    snap = state.snapshot()
    neg = state.get("negative_since")
    lasted = f", for {state.clock() - neg:.0f} s" if neg is not None else ""
    blocked = state.get("checkin_blocked_until") - state.clock()
    cool = f"check-ins paused for {blocked / 60:.1f} more min" if blocked > 0 else "check-ins allowed"
    brain = bmo.brain
    if isinstance(brain, llm_guard.MockBrain):
        calls = f"mock replies: {brain.calls}"
    elif getattr(brain, "budget", None) is not None:
        calls = f"Claude calls today: {brain.budget.used_today}/{brain.budget.daily}"
    else:
        calls = ""
    return f"  (face: {snap.emotion}{lasted} | {cool} | {calls})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mock", action="store_true", help="canned replies, no Claude API calls")
    ap.add_argument("--camera", action="store_true", help="read your face with the webcam")
    ap.add_argument("--quiet", action="store_true", help="print replies only, don't speak")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="  [%(levelname)s] %(message)s")
    if args.mock:
        config.MOCK_LLM = True
    if not config.MOCK_LLM and not config.ANTHROPIC_API_KEY:
        print("No ANTHROPIC_API_KEY found.\n"
              f"  1. Copy {config.BASE_DIR / '.env.example'} to {config.BASE_DIR / '.env'}\n"
              "  2. Put your key on the ANTHROPIC_API_KEY= line and set BMO_MOCK_LLM=0\n"
              "  (or run with --mock to try BMO without the API)")
        return 1

    clock = Clock()
    state = StateManager(clock=clock)
    bmo = TypedBMO(state, speak=not args.quiet)
    state.set(online=True)
    if hasattr(bmo.brain, "warm_up"):  # load the SDK while you read the greeting
        import threading
        threading.Thread(target=bmo.brain.warm_up, daemon=True).start()

    detector = None
    if args.camera:
        from emotion_detector import EmotionDetector
        from hw.camera import make_camera
        detector = EmotionDetector(state, make_camera)
        detector.start()
        detector.ready.wait(15)
        print("Webcam on: BMO reads your face. Press Enter at the prompt to let BMO look.")
    else:
        state.update_emotion("neutral", True)

    mode = "mock replies (no API)" if config.MOCK_LLM else f"Claude {config.CLAUDE_MODEL}"
    print(f"\nBMO text test - {mode}. Type /help for commands.\n")

    def command(text: str) -> None:
        parts = text.split()
        cmd, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else "")
        if cmd == "/quit":
            raise Quit()
        if cmd == "/help":
            print(HELP)
        elif cmd == "/status":
            print(status(state, bmo))
        elif cmd == "/face":
            if detector is not None:
                print("  (the webcam is reading your face; /face is for the pretend camera)")
            elif arg in EMOTIONS:
                state.update_emotion(arg, True)
                print(f"  (camera now reads: {arg})")
                if arg in config.NEGATIVE_EMOTIONS:
                    print(f"  (now /wait {config.CHECKIN_AFTER_S + 1:.0f} - BMO checks in after {config.CHECKIN_AFTER_S:.0f} s "
                          "of sad or angry)")
            else:
                print(f"  (pick one of: {', '.join(EMOTIONS)})")
        elif cmd == "/wait":
            try:
                secs = float(arg or config.CHECKIN_AFTER_S + 1)
            except ValueError:
                secs = config.CHECKIN_AFTER_S + 1
            clock.offset += secs
            if detector is None:
                state.update_emotion(state.emotion, True)  # the camera keeps seeing the same face
            print(f"  ({secs:.0f} s pass)")
            reason = why_no_checkin(state)
            if reason:
                print(reason)
        elif cmd == "/b2":
            bmo.show_emotion()
        elif cmd == "/b3":
            bmo.checkin(auto=False)
        else:
            print("  (unknown command - /help)")

    bmo.on_command = command
    bmo.say(V.GREETING, cache=True)
    try:
        while True:
            # the real app checks this every frame; here, every time you press Enter
            if state.should_check_in():
                print(status(state, bmo))
                bmo.checkin(auto=True)
                state.set_mode("idle")
                continue
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if not text:
                if detector is not None:
                    print(status(state, bmo))
                continue
            if text.startswith("/"):
                command(text)
                state.set_mode("idle")
                continue
            m = WAKE_RE.match(text)
            if not m:
                print("  (BMO is idle and didn't hear its name - start with \"hey bmo\")")
                continue
            rest = text[m.end():].strip()
            bmo._trigger = "wake"
            try:
                if rest:  # "hey bmo, what's ...": wake + question in one breath
                    bmo.chime()
                    now = time.perf_counter()
                    if bmo.respond(V.Turn(rest, now, now, 0.0, 0.0)):
                        bmo.converse(first_timeout=config.FOLLOWUP_WINDOW_S, say_didnt_catch=False)
                else:
                    bmo.on_talk()
            except llm_guard.BudgetExceeded:
                bmo.say(V.BUDGET_LINE, cache=True)
            except V.OfflineError as exc:
                print(f"  [offline] {exc}")
                bmo.say(V.OFFLINE_LINE, cache=True)
            except V.SafetyStop:
                pass
            finally:
                state.end_followup()
                state.set_mode("idle")
    except (Quit, KeyboardInterrupt):
        pass
    finally:
        state.stop_event.set()
        if detector is not None:
            detector.join(timeout=3)
        bmo.audio.close()
        print("\nbye! Usage per call is in logs/llm_usage.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
