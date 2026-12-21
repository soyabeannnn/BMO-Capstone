"""BMO entry point.

Startup (HTA step 1): single-instance lock -> logging -> build modules ->
start emotion / voice / gpio / metrics threads -> pygame display loop on the
MAIN thread (pygame requires it). Loading face shows until the camera is up,
then BMO greets the user.

Shutdown (HTA step 7, X twice / Esc): set the shared stop_event, stop audio,
close the camera, join every thread, pygame.quit().
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import tempfile
from pathlib import Path

import config
from state_manager import StateManager

log = logging.getLogger("bmo")


# --------------------------------------------------------------------------
# Single instance
# --------------------------------------------------------------------------
class SingleInstance:
    """fcntl lock in $XDG_RUNTIME_DIR (msvcrt on Windows laptops).

    More robust than the HTA's pgrep check: the OS releases the lock if BMO
    crashes, so a stale PID can never block the next launch.
    """

    def __init__(self, name: str = "bmo.lock"):
        base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        self.path = Path(base) / name
        self._fh = None

    def acquire(self) -> bool:
        self._fh = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._fh.close()
            self._fh = None
            return False
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(str(os.getpid()))
        self._fh.flush()
        return True

    def release(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def setup_logging() -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if os.getenv("BMO_DEBUG") else logging.INFO)
    fh = logging.handlers.RotatingFileHandler(config.LOG_DIR / "bmo.log", maxBytes=2_000_000,
                                              backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


class _NullAudio:
    """Stand-in when the sound card can't be opened: BMO still shows faces and
    buttons still work; voice features just stay quiet."""
    def read16k(self, n):
        import numpy as np
        import time
        time.sleep(n / config.STT_SAMPLE_RATE)
        return np.zeros(n, dtype=np.int16)

    def record_utterance(self, *a, **k):
        import time
        return None, time.perf_counter()

    def play(self, *a, **k):
        return None

    def play_wav(self, *a, **k):
        return None

    def close_capture(self):
        pass

    def stop_playback(self):
        pass

    def close(self):
        pass


def main() -> int:
    lock = SingleInstance()
    if not lock.acquire():
        print("BMO is already running.")  # second launch does nothing
        return 0

    setup_logging()
    log.info("starting BMO (mode=%s, model=%s)", config.HW_MODE, config.CLAUDE_MODEL)
    state = StateManager(settings_file=config.SETTINGS_FILE)
    state.set_mode("loading")

    # Display first so the loading face is up immediately.
    from display import Display
    display = Display(state)
    display.draw()

    threads = []
    buttons = None
    audio = None
    try:
        from emotion_detector import EmotionDetector
        from hw.camera import make_camera
        emotion = EmotionDetector(state, make_camera)
        threads.append(emotion)

        try:
            from hw.audio_io import AudioIO
            audio = AudioIO(state, state.stop_event)
        except Exception:
            log.exception("audio unavailable - continuing without sound")
            audio = _NullAudio()

        from metrics import MetricsThread, checkins_logger, games_logger, voice_latency_logger
        from voice_response import VoiceAssistant
        from wake_word import WakeWordDetector
        voice = VoiceAssistant(state, audio, WakeWordDetector(),
                               latency_csv=voice_latency_logger(),
                               startup_ready=emotion.ready,
                               games_csv=games_logger(),
                               checkins_csv=checkins_logger())
        threads.append(voice)
        threads.append(MetricsThread(state))

        if config.IS_PI:
            try:
                from hw.buttons import GpioButtons
                buttons = GpioButtons(state)
                buttons.start()
            except Exception:
                log.exception("GPIO buttons unavailable - keyboard 1-7/P still works")

        for t in threads:
            t.start()

        display.run()  # blocks on the main thread until close
    except KeyboardInterrupt:
        pass
    finally:
        log.info("shutting down")
        state.set_mode("closing")
        state.stop_event.set()
        if audio is not None:
            audio.stop_playback()
        for t in threads:
            t.join(timeout=5)
            if t.is_alive():
                log.warning("thread %s did not stop in time", t.name)
        if audio is not None:
            audio.close()
        if buttons is not None:
            buttons.close()
        display.close()
        lock.release()
        log.info("bye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
