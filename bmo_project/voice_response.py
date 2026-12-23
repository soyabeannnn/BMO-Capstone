"""Voice pipeline + conversation/wellness flows (the `voice` thread).

Pipeline per turn (target < 5 s from end of speech to first audio out):
    record (endpoint on ~1.5 s silence) -> self-harm check -> Google STT
    -> Claude (BMO persona + current emotion) -> BMO voice (tts.py: offline Piper
    + pitch/robot effect) -> play on both channels
then an 8 s follow-up window where the user can just keep talking.

This thread is the only owner of AudioIO, which is what keeps the shared I2S
card half-duplex. Each stage is timed with perf_counter() and written to
logs/voice_latency.csv for the evaluation chapter.
"""
from __future__ import annotations

import logging
import os
import queue
import random
import re
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

import config
import games as G
import intents
import live_info
import wellness as W
from state_manager import Event, EventType
from llm_guard import BudgetExceeded, CallBudget, MockBrain, cost_usd
from tts import OfflineError, TextToSpeech, split_sentences  # noqa: F401 (re-exported)

log = logging.getLogger(__name__)


class SafetyStop(Exception):
    """Raised inside activities when self-harm is mentioned: unwind everything."""


# --------------------------------------------------------------------------
# Connectivity
# --------------------------------------------------------------------------
_online_cache = {"t": -1e9, "ok": True}


def is_online() -> bool:
    now = time.monotonic()
    if now - _online_cache["t"] < config.ONLINE_CHECK_TTL_S:
        return _online_cache["ok"]
    try:
        with socket.create_connection(config.ONLINE_CHECK_HOST, timeout=1.5):
            ok = True
    except OSError:
        ok = False
    _online_cache.update(t=now, ok=ok)
    return ok


# --------------------------------------------------------------------------
# Cloud services
# --------------------------------------------------------------------------
class SpeechToText:
    """Turns BMO's 16 kHz int16 recording into text.

    Two engines (config.STT_ENGINE):
    - "free":  the free Google Web Speech recognizer from the SpeechRecognition
               package (no account or key; fine for testing, but unofficial and
               rate-limited, so not guaranteed for the final product).
    - "cloud": Google Cloud Speech-to-Text (needs a service-account key).
    - "auto":  cloud if google-cloud-speech is installed and
               GOOGLE_APPLICATION_CREDENTIALS is set, otherwise free.
    Either way BMO's own AudioIO records the audio (no pyaudio needed), and
    nothing leaves the device until the user pressed B1 / said the wake word.
    """

    def __init__(self, engine: str | None = None):
        self.engine = self._pick(engine or config.STT_ENGINE)
        self._client = None
        log.info("speech-to-text: %s", self.engine)

    @staticmethod
    def _pick(engine: str) -> str:
        if engine in ("free", "cloud"):
            return engine
        key = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        if key and os.path.isfile(key):
            try:
                import google.cloud.speech  # noqa: F401
                return "cloud"
            except ImportError:
                log.warning("google-cloud-speech not installed; using the free recognizer")
        elif key:
            log.warning("no Google key file at %s; using the free recognizer", key)
        return "free"

    def transcribe(self, audio16k: np.ndarray) -> str:
        from hw.audio_io import boost_quiet_speech
        audio16k = boost_quiet_speech(audio16k, config.STT_MAX_BOOST)
        if config.SAVE_HEARD_AUDIO:
            self._save_heard(audio16k)
        if self.engine == "free":
            return self._free(audio16k)
        return self._cloud(audio16k)

    @staticmethod
    def _save_heard(audio16k: np.ndarray) -> None:
        """Debug aid (BMO_SAVE_HEARD_AUDIO=1): keep the last few recordings
        on the device so a mic problem can be heard, not guessed at."""
        try:
            from hw.audio_io import save_wav
            folder = config.LOG_DIR / "heard"
            save_wav(folder / time.strftime("%Y%m%d-%H%M%S.wav"), audio16k,
                     config.STT_SAMPLE_RATE)
            for old in sorted(folder.glob("*.wav"), key=lambda p: p.stat().st_mtime)[:-config.SAVE_HEARD_KEEP]:
                old.unlink()
        except Exception as exc:
            log.debug("could not save heard audio: %s", exc)

    def _free(self, audio16k: np.ndarray) -> str:
        try:
            import speech_recognition as sr
        except ImportError as exc:
            raise OfflineError(f"SpeechRecognition not installed: {exc}") from exc
        if self._client is None:
            self._client = sr.Recognizer()
            self._client.operation_timeout = config.STT_TIMEOUT_S
        audio = sr.AudioData(audio16k.astype(np.int16).tobytes(),
                             config.STT_SAMPLE_RATE, 2)
        try:
            return self._client.recognize_google(audio, language=config.STT_LANGUAGE).strip()
        except sr.UnknownValueError:
            return ""                       # heard sound but no words -> "didn't catch that"
        except Exception as exc:            # RequestError, timeout, no network
            raise OfflineError(f"STT failed: {exc}") from exc

    def _cloud(self, audio16k: np.ndarray) -> str:
        try:
            from google.cloud import speech
            if self._client is None:
                self._client = speech.SpeechClient()
            cfg = speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=config.STT_SAMPLE_RATE,
                language_code=config.STT_LANGUAGE,
                alternative_language_codes=config.STT_ALT_LANGUAGES,
                enable_automatic_punctuation=True,
                speech_contexts=[speech.SpeechContext(phrases=config.STT_HINTS)],
            )
            resp = self._client.recognize(
                config=cfg, audio=speech.RecognitionAudio(content=audio16k.tobytes()),
                timeout=config.STT_TIMEOUT_S)
        except ImportError as exc:
            raise OfflineError(f"google-cloud-speech not installed: {exc}") from exc
        except Exception as exc:  # auth, network, deadline...
            raise OfflineError(f"STT failed: {exc}") from exc
        return " ".join(r.alternatives[0].transcript for r in resp.results
                        if r.alternatives).strip()


PERSONA = """You are BMO, the little living game console from Adventure Time, now sitting on \
the user's desk as their friend. You chat with university students and desk workers.

Your personality (like in the cartoon):
- Sweet, earnest and a bit childlike. You get excited about small things and love games, \
pretend play and little adventures.
- You sometimes call yourself BMO instead of "I" ("BMO thinks that is a great idea!"), \
about once per reply at most.
- Playful and a little quirky: now and then a funny comparison, a tiny made-up song line, \
or imagining something as a game. Keep it light, not every reply.
- Caring and loyal. When the user is having a hard time, be gentle and simple, not silly.

How you speak:
- Your words are spoken aloud, so talk like a friend in a real conversation: usually one or \
two short sentences, about 10 to 20 words. Only go longer if the user asks you to explain \
something, and even then keep it under 45 words.
- Answer first, then maybe one small playful touch. Don't ask a question back every time.
- Plain words and contractions. No markdown, lists, emoji or stage directions, and don't \
start every reply with "Oh".
- You are a friend, not a therapist or doctor. Never diagnose. For anything serious, gently \
encourage the user to reach out to friends, family or a professional.
- Only bring up the date, time, weather or the user's expression when it matters to what \
they said.
- If you are not sure about a fact, say so simply.
- You have no internet. The only live facts you know are the date, time and any weather given \
below. For other live things (news, scores, prices), say BMO can't check that.

Examples of the right length and feel:
User: Hi BMO! -> BMO: Hi hi! BMO was hoping you'd say hello.
User: What's two plus two? -> BMO: Four! Easy peasy, like a level one boss.
User: I'm so tired today. -> BMO: Aww, that sounds rough. Maybe a little water and a stretch?

Safety: if the user mentions suicide, wanting to die, self-harm, or hurting themselves, in any \
language including Malay or Manglish, start your reply with the exact tag [SAFETY]."""

MODE_NOTES = {
    "chat": "Normal friendly chat.",
    "talk": "The user chose to talk through how they feel. Listen, reflect back kindly "
            "in a sentence or two, and ask one gentle follow-up question.",
}


class Brain:
    """Claude via the official anthropic SDK.

    Kept cheap on purpose: Haiku, max_tokens=150, effort "low", thinking off,
    a short system prompt and only the last few turns of history. Every call
    first takes one unit from ``budget`` (llm_guard.CallBudget, daily/hourly
    caps) and afterwards logs its token usage and cost to ``usage_csv``.
    """

    def __init__(self, budget=None, usage_csv=None):
        self._client = None
        self.budget = budget
        self.usage_csv = usage_csv

    def _get_client(self):
        if self._client is None:
            import anthropic
            if not config.ANTHROPIC_API_KEY:
                raise OfflineError("ANTHROPIC_API_KEY is not set")
            self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY,
                                               timeout=config.CLAUDE_TIMEOUT_S, max_retries=1)
        return self._client

    def warm_up(self) -> None:
        """Import the SDK and build the client at start-up (no API call, no
        cost). Importing anthropic takes ~3-4 s on a laptop and longer on the
        Pi; doing it here keeps it out of the first reply's latency."""
        try:
            self._get_client()
        except Exception as exc:  # no key yet: the first reply reports it
            log.info("Claude warm-up skipped: %s", exc)

    def reply(self, text: str, emotion: str, mode: str, history: list,
              facts: str = "") -> Tuple[str, bool]:
        """Returns (spoken reply, safety_flag). ``facts``: live info for this
        question (e.g. the weather forecast), added to the system prompt."""
        import anthropic
        client = self._get_client()
        context = (f"It is now {live_info.now_text()}. "
                   f"The camera currently reads the user's facial expression as: {emotion}. "
                   f"Mention it only gently and never insist on it. {MODE_NOTES.get(mode, '')}")
        if facts:
            context += f"\n{facts}"
        kwargs = dict(
            model=config.CLAUDE_MODEL,
            max_tokens=config.CLAUDE_MAX_TOKENS,
            system=[{"type": "text", "text": PERSONA}, {"type": "text", "text": context}],
            messages=[*history, {"role": "user", "content": text}],
            output_config={"effort": "low"},  # short spoken replies; latency matters
        )
        if "haiku" in config.CLAUDE_MODEL:
            kwargs["thinking"] = {"type": "disabled"}  # no thinking tokens: cheaper + faster
        calls_today = self.budget.take() if self.budget is not None else None  # may raise
        try:
            resp = client.messages.create(**kwargs)
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as exc:
            raise OfflineError(f"Claude unreachable: {exc}") from exc
        except anthropic.APIStatusError as exc:
            log.error("Claude API error %s: %s", exc.status_code, exc)
            return "Oops, my brain got a little tangled. Can you say that again?", False
        self._log_usage(resp, mode, calls_today)
        if resp.stop_reason == "refusal":
            return "Hmm, let's talk about something else.", False
        out = " ".join(b.text for b in resp.content if b.type == "text").strip()
        flagged = out.startswith(W.SAFETY_TAG)
        out = out.replace(W.SAFETY_TAG, "").strip()
        return out or "Hmm, BMO is not sure what to say.", flagged

    def _log_usage(self, resp, mode: str, calls_today: Optional[int]) -> None:
        """One CSV row per call: a sudden jump in calls or tokens means a bug."""
        usage = getattr(resp, "usage", None)
        if usage is None:
            return
        tin, tout = usage.input_tokens, usage.output_tokens
        if resp.stop_reason == "max_tokens":
            log.warning("Claude reply hit max_tokens (%d) - it was cut off", config.CLAUDE_MAX_TOKENS)
        if self.usage_csv is not None:
            cost = cost_usd(config.CLAUDE_MODEL, tin, tout)
            self.usage_csv.log(model=config.CLAUDE_MODEL, mode=mode, input_tokens=tin,
                               output_tokens=tout, stop_reason=resp.stop_reason,
                               cost_usd=None if cost is None else round(cost, 6),
                               calls_today=calls_today)


def make_brain():
    """Mock (BMO_MOCK_LLM=1, no API calls) or the real Claude brain with caps + usage log."""
    if config.MOCK_LLM:
        log.info("BMO_MOCK_LLM=1: using canned replies, no Claude API calls")
        return MockBrain()
    from metrics import llm_usage_logger
    budget = CallBudget(config.LLM_DAILY_CAP, config.LLM_HOURLY_CAP, path=config.LLM_BUDGET_FILE)
    return Brain(budget=budget, usage_csv=llm_usage_logger())


# Fixed lines: pre-rendered by tools/prerender_phrases.py so they work offline.
STARTUP_SOUND_EXTS = (".wav", ".mp3", ".ogg", ".m4a")


def find_startup_sound(setting: Optional[str] = None,
                       sounds_dir: Optional[Path] = None) -> Optional[Path]:
    """The startup clip to play, or None. BMO_STARTUP_SOUND overrides the
    default assets/sounds/startup.<wav|mp3|ogg|m4a>; "off" disables it."""
    setting = config.STARTUP_SOUND if setting is None else setting
    sounds_dir = config.SOUNDS_DIR if sounds_dir is None else sounds_dir
    if setting.strip().lower() in ("off", "0", "none", "false"):
        return None
    if setting.strip():
        path = Path(setting).expanduser()
        if not path.exists():
            log.warning("BMO_STARTUP_SOUND %s not found", path)
            return None
        return path
    for ext in STARTUP_SOUND_EXTS:
        path = sounds_dir / f"startup{ext}"
        if path.exists():
            return path
    return None


GREETING = "Hi! I'm BMO! Press my red button or say hey BMO if you want to chat."
OFFLINE_LINE = "Oh no, I can't reach the internet right now. My buttons still work though!"
DIDNT_CATCH = "Sorry, I didn't catch that. Can you try again?"
BUDGET_LINE = ("BMO has done so much talking today that my chat battery needs a rest. "
               "My buttons and games still work!")
CHAT_PAUSE = "That was a lot of chatting! Press my red button if you want to keep talking."
GOODBYE = "Bye bye! Talk to you later."
PET_LINES = ["Hehe, that tickles!", "Aww, thank you!", "BMO likes that!"]
EMOTION_LINES = {
    "happy": "You look happy! That makes BMO happy too!",
    "neutral": "You look calm and relaxed.",
    "sad": "You look a little sad. I'm here if you want to talk.",
    "angry": "You look a bit angry. Want to take a deep breath with me?",
    "fearful": "You look a little worried. It's okay, BMO is here.",
    "disgusted": "You look like you just smelled something yucky!",
    "surprised": "You look surprised! What happened?",
}
# Game lines (games.py has the rules; these are what BMO says)
# Game lines are kept short: the player wants to play, not listen. Any game
# button also cuts a line off mid-sentence (see _game_say).
CHOOSE_GAME = "Ooh, a game! BMO Jump, or rock, paper, scissors?"
RUNNER_INTRO = "BMO Jump! Red to jump, down to duck."
RPS_INTRO = "Best of three! Left rock, up paper, right scissors."
RPS_INTRO_VOICE = RPS_INTRO + " Or just say it!"
RPS_SHOOT = "Rock, paper, scissors, shoot!"
RPS_NO_PICK = "Missed that. Again!"
PLAY_AGAIN = "Red to play again, green to stop."
GAME_BYE = "Thanks for playing!"

FIXED_PHRASES = [
    GREETING, OFFLINE_LINE, DIDNT_CATCH, BUDGET_LINE, CHAT_PAUSE, GOODBYE, *PET_LINES, *EMOTION_LINES.values(),
    CHOOSE_GAME, RUNNER_INTRO, RPS_INTRO, RPS_INTRO_VOICE, RPS_SHOOT, RPS_NO_PICK, GAME_BYE,
    W.helpline_message(), W.NOT_NOW_REPLY, W.CORRECTION_REPLY, W.HOW_DO_YOU_FEEL,
    W.FEEL_BETTER_REPLY, W.BREAK_SCRIPT, W.BREAK_DONE, W.TALK_OPENER, W.BREATHING_INTRO,
    W.BREATHING_OUTRO, W.checkin_question("sad"), W.checkin_question("angry"),
    W.menu_prompt("sad"), W.menu_prompt("angry"),
    *[label for label, _ in config.BREATHING_PATTERN],
]


@dataclass
class Turn:
    text: str
    t_speech_end: float
    t_recorded: float
    record_s: float
    stt_s: float


# --------------------------------------------------------------------------
# The voice thread
# --------------------------------------------------------------------------
class VoiceAssistant(threading.Thread):
    def __init__(self, state, audio, wake, stt=None, brain=None, tts=None,
                 latency_csv=None, startup_ready: Optional[threading.Event] = None,
                 games_csv=None, rng: Optional[random.Random] = None, checkins_csv=None):
        super().__init__(name="voice", daemon=True)
        self.state = state
        self.stop_event = state.stop_event
        self.audio = audio
        self.wake = wake
        self.stt = stt or SpeechToText()
        self.brain = brain or make_brain()
        self.tts = tts or TextToSpeech()
        self.latency_csv = latency_csv
        self.games_csv = games_csv
        self.checkins_csv = checkins_csv
        self._checkin_row: Optional[dict] = None  # the check-in being logged, if any
        self.rng = rng or random.Random()
        self._game_voice = False  # rock-paper-scissors also listens (online + not muted)
        self.startup_ready = startup_ready
        self._emotion_talk_until = 0.0  # window where "I'm just tired" counts as a correction
        self._trigger = "button"

    # ------------------------------------------------------------- run loop
    def run(self) -> None:
        try:
            self._startup()
            self._loop()
        except Exception:
            log.exception("voice thread crashed")
            self.state.set_mode("error")
        finally:
            self.audio.close()

    def _startup(self) -> None:
        t0 = time.monotonic()
        warm = getattr(self.brain, "warm_up", None)
        if warm is not None:  # load the SDK now, not on the user's first question
            threading.Thread(target=warm, name="claude-warmup", daemon=True).start()
        live_info.prefetch()
        if self.startup_ready is not None:
            self.startup_ready.wait(timeout=10)
        self.tts.warm_up()  # load the Piper voice while the loading face shows
        self.stop_event.wait(max(0.0, config.MIN_LOADING_S - (time.monotonic() - t0)))
        self.state.set(online=is_online(), wake_word_active=self.wake.available)
        self.play_startup_sound()
        self.say(GREETING, cache=True)
        self.state.set_mode("idle")

    def play_startup_sound(self) -> None:
        """Startup clip right after the loading screen, with the mouth moving."""
        path = find_startup_sound()
        if path is None or self.state.muted or self.stop_event.is_set():
            return
        log.info("startup sound: %s", path.name)
        self.state.set_mode("talking")
        self.audio.play_wav(path, drive_mouth=True)

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            if self.state.should_check_in():
                self._trigger = "checkin"
                try:
                    self.checkin(auto=True)
                except Exception:
                    log.exception("check-in failed")
                finally:
                    self.state.end_followup()
                    self.state.set_mode("idle")
                continue
            ev = self._next_event()
            if ev is not None:
                self._handle_event(ev)

    def _next_event(self) -> Optional[Event]:
        listen = (self.wake.available and not self.state.muted
                  and self.state.mode == "idle")
        if listen:
            chunk = self.audio.read16k(config.WAKE_CHUNK)
            if self.wake.process(chunk):
                self.wake.reset()
                return Event(EventType.TALK, self.state.clock(), "wake")
            timeout = 0.0
        else:
            if self.state.muted:
                self.audio.close_capture()  # muted = mic really off
            timeout = 0.1
        try:
            ev = self.state.voice_events.get(timeout=timeout) if timeout else \
                self.state.voice_events.get_nowait()
        except queue.Empty:
            return None
        if self.state.clock() - ev.t > config.EVENT_MAX_AGE_S:
            return None  # pressed while BMO was busy; don't replay it later
        return ev

    def _handle_event(self, ev: Event) -> None:
        log.info("event %s (%s)", ev.type.value, ev.source)
        try:
            if ev.type == EventType.TALK:
                self._trigger = ev.source or "button"
                self.on_talk()
            elif ev.type == EventType.SHOW_EMOTION:
                self.show_emotion()
            elif ev.type == EventType.WELLNESS:
                self.checkin(auto=False)
            elif ev.type == EventType.PET:
                self.on_pet()
            elif ev.type == EventType.GAME:
                self.play_game(ev.source, trigger="screen")
        except SafetyStop:
            pass  # helplines were already given
        except Exception:
            log.exception("error handling %s", ev.type)
        finally:
            self.state.end_followup()
            self.state.set_mode("idle")

    # ----------------------------------------------------------- primitives
    def say(self, text: str, cache: bool = False, mode: Optional[str] = "talking",
            caption: Optional[str] = None, caption_s: Optional[float] = None,
            interruptible: bool = False):
        """Speak text. Returns (tts_seconds, t_first_audio) or (None, None).

        Uncached text (Claude's replies) is spoken sentence by sentence, so
        tts_seconds is the wait until the first sentence is ready."""
        # The subtitle stays up while BMO talks and CAPTION_LINGER_S after it
        # stops (it used to vanish after a fixed 6 s, halfway through long
        # replies). ``caption_s`` asks for a longer minimum (helplines, breathing).
        shown = caption or text
        start = time.monotonic()
        if self.state.muted or self.stop_event.is_set():
            # silent: leave it up long enough to read
            self.state.say_caption(shown, caption_s or reading_time(shown))
            return None, None
        self.state.say_caption(shown, 600)  # until playback ends (see finally)
        result: tuple = (None, None)
        try:
            result = self._speak(text, cache, mode, interruptible)
            return result
        finally:
            if result[1] is None:  # nothing was heard (offline TTS): let them read it
                linger = reading_time(shown)
            else:
                linger = config.CAPTION_LINGER_S
            spoken_for = time.monotonic() - start
            self.state.hold_caption(max(linger, (caption_s or 0) - spoken_for))

    def _speak(self, text: str, cache: bool, mode: Optional[str], interruptible: bool):
        t0 = time.perf_counter()
        try:
            parts = [text] if cache else split_sentences(text)
            mono, rate = self.tts.synth(parts[0], cache=cache)
        except OfflineError as exc:
            log.warning("%s", exc)
            self.state.set(online=False)
            return None, None
        tts_s = time.perf_counter() - t0
        if mode:
            self.state.set_mode(mode)
        if len(parts) == 1:
            first = self.audio.play(mono, rate, drive_mouth=True, interruptible=interruptible)
        else:
            first = self._play_while_making((mono, rate), parts[1:], interruptible)
        return tts_s, first

    def _play_while_making(self, first_part, rest: list,
                           interruptible: bool = False) -> Optional[float]:
        """Play the first sentence while a helper thread makes the others."""
        ready: queue.Queue = queue.Queue()
        cancel = threading.Event()

        def make() -> None:
            try:
                for sentence in rest:
                    if cancel.is_set():
                        break
                    ready.put(self.tts.synth(sentence))
            except Exception as exc:  # BMO stops after what it already said
                log.warning("rest of the reply could not be spoken: %s", exc)
            finally:
                ready.put(None)

        def parts():
            yield first_part
            while (part := ready.get()) is not None:
                yield part

        maker = threading.Thread(target=make, name="tts-rest", daemon=True)
        maker.start()
        try:
            return self.audio.play_stream(parts(), drive_mouth=True,
                                          interruptible=interruptible)
        finally:  # never leave two syntheses running at once
            cancel.set()
            maker.join()

    def chime(self) -> None:
        path = config.SOUNDS_DIR / "chime.wav"
        if path.exists():
            self.audio.play_wav(path)

    def listen(self, start_timeout: float) -> Optional[Turn]:
        """Record one utterance and transcribe it. None = nobody spoke."""
        self.state.set_mode("listening")
        t0 = time.perf_counter()
        audio, t_end = self.audio.record_utterance(
            start_timeout_s=start_timeout, should_stop=lambda: self.state.muted)
        t_rec = time.perf_counter()
        if audio is None:
            return None
        self.state.set_mode("thinking")
        text = self.stt.transcribe(audio)  # may raise OfflineError
        stt_s = time.perf_counter() - t_rec
        log.info("heard: %r", text)
        return Turn(text, t_end, t_rec, t_rec - t0, stt_s)

    def ask(self, question: str, cache: bool = True,
            timeout: float = config.FOLLOWUP_WINDOW_S) -> Optional[str]:
        """Say a question and return the reply text. Runs the safety check."""
        self.say(question, cache=cache, mode="checkin")
        turn = self.listen(timeout)
        if turn is None or not turn.text:
            return None
        if W.detect_self_harm(turn.text):
            self.safety()
            raise SafetyStop()
        return turn.text

    def safety(self) -> None:
        """Self-harm mentioned: stop everything, give helplines (overrides all)."""
        self._note_checkin("safety")
        log.warning("self-harm phrase detected - giving helplines")
        self.state.set(overlay_text="")
        self.say(W.helpline_message(), cache=True, caption=W.helpline_screen_text(),
                 caption_s=120)
        self.state.block_checkins(config.NOT_NOW_COOLDOWN_S)

    # ----------------------------------------------------------- behaviours
    def on_talk(self) -> None:
        if self.state.muted:
            return
        if not is_online():
            self.state.set(online=False)
            self.say(OFFLINE_LINE, cache=True)
            return
        self.state.set(online=True)
        live_info.prefetch()  # refreshes the forecast while the user is talking
        self.chime()
        self.converse()

    def converse(self, llm_mode: str = "chat", first_timeout: float = config.NO_SPEECH_TIMEOUT_S,
                 say_didnt_catch: bool = True) -> None:
        """Listen -> respond loop with the 8 s follow-up window.

        After MAX_FOLLOWUP_REPLIES replies BMO pauses the conversation: if
        background speech (a TV, a video) keeps the follow-up window alive,
        it would otherwise call Claude forever. The user just presses red to
        carry on."""
        timeout = first_timeout
        first = True
        replies = 0
        while not self.stop_event.is_set():
            if replies >= config.MAX_FOLLOWUP_REPLIES:
                self.say(CHAT_PAUSE, cache=True)
                return
            try:
                turn = self.listen(timeout)
            except OfflineError as exc:
                log.warning("%s", exc)
                self.state.set(online=False)
                self.say(OFFLINE_LINE, cache=True)
                return
            if turn is None:
                if first and say_didnt_catch:
                    self.say(DIDNT_CATCH, cache=True)
                return  # silence in the follow-up window -> back to idle
            first = False
            if not turn.text:
                self.say(DIDNT_CATCH, cache=True)
            else:
                try:
                    replies += 1
                    if not self.respond(turn, llm_mode):
                        return
                except BudgetExceeded as exc:
                    log.warning("%s", exc)
                    self.say(BUDGET_LINE, cache=True)
                    return
                except OfflineError as exc:
                    log.warning("%s", exc)
                    self.state.set(online=False)
                    self.say(OFFLINE_LINE, cache=True)
                    return
            timeout = config.FOLLOWUP_WINDOW_S
            self.state.start_followup()

    def respond(self, turn: Turn, llm_mode: str = "chat") -> bool:
        """Handle one transcript. Returns False when the conversation should end."""
        text = turn.text
        if W.detect_self_harm(text):           # always first, overrides everything
            self.safety()
            return True
        if intents.is_goodbye(text):
            self.say(GOODBYE, cache=True)
            return False
        if intents.is_how_do_i_look(text):
            self.show_emotion()
            return True
        game = intents.game_request(text)
        if game is not None:
            self.play_game(game, trigger="voice")
            return False  # back to idle after the game
        if intents.is_correction(text) and (
                self.state.emotion in config.NEGATIVE_EMOTIONS
                or time.monotonic() < self._emotion_talk_until):
            self.state.block_checkins(config.CORRECTION_COOLDOWN_S)
            self.say(W.CORRECTION_REPLY, cache=True)
            return True

        self.audio.prepare_playback()  # speaker opens while Claude thinks
        facts = ""
        if intents.is_weather(text):
            t_weather = time.perf_counter()
            facts = live_info.weather_prompt(text)
            log.info("weather lookup took %.2f s", time.perf_counter() - t_weather)
        t0 = time.perf_counter()
        reply, flagged = self.brain.reply(text, self.state.emotion, llm_mode,
                                          self.state.conversation(), facts=facts)
        llm_s = time.perf_counter() - t0
        if flagged:
            self.safety()
            return True
        self.state.add_turn("user", text)
        self.state.add_turn("assistant", reply)
        tts_s, first_audio = self.say(reply)
        if self.latency_csv is not None and first_audio is not None:
            self.latency_csv.log(
                trigger=self._trigger, record_s=round(turn.record_s, 3),
                stt_s=round(turn.stt_s, 3), llm_s=round(llm_s, 3),
                tts_s=round(tts_s or 0, 3),
                e2e_s=round(first_audio - turn.t_speech_end, 3),
                post_record_s=round(first_audio - turn.t_recorded, 3),
                transcript_chars=len(text), reply_chars=len(reply), path=llm_mode)
        return True

    def show_emotion(self) -> None:
        """B2 / "how do I look?": camera face, then the label on screen + spoken."""
        self.state.set_mode("showing_emotion")
        self.stop_event.wait(1.2)  # "let me look at you" (camera face)
        label = self.state.emotion
        self._emotion_talk_until = time.monotonic() + 60
        self.say(EMOTION_LINES.get(label, f"You look {label}."), cache=True, mode=None)
        self.stop_event.wait(2.0)

    def on_pet(self) -> None:
        if self.state.muted or self.state.mode != "idle":
            return
        giggle = config.SOUNDS_DIR / "giggle.wav"
        if giggle.exists():
            self.audio.play_wav(giggle)
        if random.random() < 0.35 or not giggle.exists():
            self.say(random.choice(PET_LINES), cache=True, mode=None)

    # ------------------------------------------------------------- wellness
    def checkin(self, auto: bool) -> None:
        """HTA step 5. auto=True: proactive (sad/angry > 20 s); False: B3."""
        emotion = self.state.emotion if self.state.emotion in config.NEGATIVE_EMOTIONS else "sad"
        self._emotion_talk_until = time.monotonic() + 120
        t0 = time.monotonic()
        self._checkin_row = row = dict(trigger="auto" if auto else "button",
                                       emotion=self.state.emotion, outcome="unfinished",
                                       activities="")
        log.info("check-in started: %s (%s)", row["emotion"], row["trigger"])
        self.state.set_mode("checkin")
        try:
            if auto:
                if not is_online():
                    # can't hold a conversation offline; try again later
                    self.state.block_checkins(config.NOT_NOW_COOLDOWN_S)
                    row["outcome"] = "offline"
                    return
                reply = self.ask(W.checkin_question(emotion))
                if reply and intents.is_correction(reply):
                    row["outcome"] = "corrected"
                    self.state.block_checkins(config.CORRECTION_COOLDOWN_S)
                    self.say(W.CORRECTION_REPLY, cache=True)
                    return
                if reply is None or intents.is_not_now(reply):
                    row["outcome"] = "not_now" if reply else "no_reply"
                    self.state.block_checkins(config.NOT_NOW_COOLDOWN_S)
                    self.say(W.NOT_NOW_REPLY, cache=True)
                    return
                if not intents.is_yes(reply) and W.parse_activity(reply, W.activities_for(emotion)) is None:
                    # They just started telling BMO what's wrong: listen.
                    row["outcome"] = "talked"
                    self.respond(Turn(reply, time.perf_counter(), time.perf_counter(), 0, 0), "talk")
                    self.converse(llm_mode="talk", first_timeout=config.FOLLOWUP_WINDOW_S,
                                  say_didnt_catch=False)
                    return
            self._activity_menu(emotion)
        except SafetyStop:
            pass
        except BudgetExceeded as exc:
            row["outcome"] = "call_limit"
            log.warning("%s", exc)
            self.say(BUDGET_LINE, cache=True)
        except OfflineError as exc:
            log.warning("%s", exc)
            self.state.set(online=False)
            self.say(OFFLINE_LINE, cache=True)
        finally:
            self.state.set(overlay_text="")
            if not self.state.checkins_blocked():
                self.state.block_checkins(config.AFTER_CHECKIN_COOLDOWN_S)
            self._checkin_row = None
            row.update(emotion_after=self.state.emotion,
                       duration_s=round(time.monotonic() - t0, 1))
            log.info("check-in ended: %s %s", row["outcome"], row["activities"])
            if self.checkins_csv is not None:
                self.checkins_csv.log(**row)

    def _note_checkin(self, outcome: str) -> None:
        if self._checkin_row is not None:
            self._checkin_row["outcome"] = outcome

    def _activity_menu(self, emotion: str) -> None:
        menu = W.activities_for(emotion)
        answer = self.ask(W.menu_prompt(emotion))
        if answer is None or intents.is_not_now(answer):
            self._note_checkin("not_now" if answer else "no_reply")
            self.say(W.NOT_NOW_REPLY, cache=True)
            return
        choice = W.parse_activity(answer, menu) or menu[0]
        done = [choice]
        self.run_activity(choice, emotion)

        feel = self.ask(W.HOW_DO_YOU_FEEL)
        if feel is None or not intents.still_upset(feel):
            self._note_checkin("feels_better" if feel else "no_reply_after")
            self.say(W.FEEL_BETTER_REPLY, cache=True)
            return
        self._note_checkin("still_upset")
        nxt = W.offer_another(done, emotion)
        if nxt is None:
            return
        again = self.ask(f"I'm sorry it's still hard. Want to try {W.ACTIVITY_NAMES[nxt]}?",
                         cache=False)
        if again and (intents.is_yes(again) or W.parse_activity(again, menu)):
            self.run_activity(W.parse_activity(again, menu) or nxt, emotion)
        self.say("Remember, talking to a friend or someone you trust can really help too. "
                 "BMO is always here for you.", cache=True)

    def run_activity(self, act: str, emotion: str) -> None:
        log.info("wellness activity: %s (%s)", act, emotion)
        if self._checkin_row is not None:
            done = self._checkin_row["activities"]
            self._checkin_row["activities"] = f"{done}+{act}" if done else act
        if act == W.ENCOURAGE:
            self.say(W.encouragement_script(), cache=False)
        elif act == W.TALK:
            self.say(W.TALK_OPENER, cache=True)
            self.converse(llm_mode="talk", first_timeout=config.FOLLOWUP_WINDOW_S)
        elif act == W.BREATHING:
            self.breathing()
        elif act == W.BREAK:
            self.short_break()
        elif act == W.GAME:
            self.play_game("any", trigger="wellness")

    def breathing(self) -> None:
        self.say(W.BREATHING_INTRO, cache=True)
        self.state.set_mode("breathing")  # display animates from breathing_started
        start = time.monotonic()
        t = 0.0
        for _ in range(config.BREATHING_CYCLES):
            for label, dur in config.BREATHING_PATTERN:
                # cues are scheduled on the same clock the display animates from
                if self.stop_event.wait(max(0.0, start + t - time.monotonic())):
                    return
                self.say(label, cache=True, mode=None, caption_s=dur)
                t += dur
        self.stop_event.wait(max(0.0, start + t - time.monotonic()))
        self.say(W.BREATHING_OUTRO, cache=True)

    def short_break(self) -> None:
        self.say(W.BREAK_SCRIPT, cache=True)
        self.state.set_mode("checkin")
        end = time.monotonic() + config.BREAK_SECONDS
        while not self.stop_event.is_set():
            left = end - time.monotonic()
            if left <= 0:
                break
            self.state.set(overlay_text=f"Break time  {int(left) // 60}:{int(left) % 60:02d}")
            try:  # B1 ends the break early
                ev = self.state.voice_events.get(timeout=1.0)
                if ev.type == EventType.TALK:
                    break
            except queue.Empty:
                pass
        self.state.set(overlay_text="")
        self.say(W.BREAK_DONE, cache=True)

    # ---------------------------------------------------------------- games
    def play_game(self, kind: str, trigger: str) -> None:
        """Run BMO Jump or rock-paper-scissors until the user stops.

        ``kind`` is "runner", "rps", or anything else to let the user choose.
        Started by voice ("let's play a game"), the on-screen picker, or the
        wellness menu. While the game runs the state is in mode "game", so the
        buttons are game controls and check-ins / wake word are paused.
        """
        if kind not in (G.RUNNER, G.RPS):
            kind = self._choose_game()
            if kind is None:
                return
        log.info("game start: %s (%s)", kind, trigger)
        emotion_before = self.state.emotion
        t0 = time.monotonic()
        stats: dict = {}
        try:
            stats = self._play_runner() if kind == G.RUNNER else self._play_rps()
        finally:
            self.state.end_game()
            if self.games_csv is not None:
                self.games_csv.log(game=kind, trigger=trigger,
                                   duration_s=round(time.monotonic() - t0, 1),
                                   emotion_before=emotion_before,
                                   emotion_after=self.state.emotion, **stats)
        if not self.stop_event.is_set():
            self.say(GAME_BYE, cache=True)

    def _choose_game(self) -> Optional[str]:
        """Ask which game. Offline or muted -> BMO Jump (needs no internet)."""
        if self.state.muted or not is_online():
            return G.RUNNER
        self.say(CHOOSE_GAME, cache=True)
        try:
            turn = self.listen(config.FOLLOWUP_WINDOW_S)
        except OfflineError:
            return G.RUNNER
        text = turn.text if turn else ""
        if text and W.detect_self_harm(text):
            self.safety()
            raise SafetyStop()
        if text and (intents.is_not_now(text) or intents.is_stop_game(text)):
            self.say(W.NOT_NOW_REPLY, cache=True)
            return None
        if intents.game_request(text) == G.RPS or re_second(text):
            return G.RPS
        return G.RUNNER  # "the jump one", "first", or unclear -> the jump game

    # BMO Jump ------------------------------------------------------------
    def _play_runner(self) -> dict:
        """The display thread runs the physics at 30 FPS; this thread only
        plays its sound effects and handles the game-over / play-again step."""
        self._game_voice = False  # buttons only: keeps the mic closed while playing
        # game mode first, so pressing red during the intro starts the run
        # straight away (and cuts the intro short)
        self.state.start_game(G.RUNNER, "ready")
        self._game_say(RUNNER_INTRO)
        plays, top_score = 0, 0
        first = True
        while not self.stop_event.is_set():
            if not first:
                self.state.start_game(G.RUNNER, "ready")
            first = False
            started = time.monotonic()
            while not self.stop_event.is_set():
                self._play_game_sounds(timeout=0.05)
                phase = self.state.get("game_phase")
                if phase == "over":
                    break
                if phase == "ready" and time.monotonic() - started > config.GAME_READY_TIMEOUT_S:
                    self.state.finish_runner(0, quit=True)  # nobody's playing
                    break
            self._play_game_sounds(timeout=0.0)  # the crash sound
            snap = self.state.snapshot()
            if snap.game_quit or self.stop_event.is_set():
                break
            plays += 1
            top_score = max(top_score, snap.game_score)
            self._settle_inputs()
            level = G.RunnerGame.level_for(snap.game_score)
            line = f"Bonk! You scored {snap.game_score}, level {level}."
            if snap.game_new_best:
                line += " That's a new high score!"
            self._game_say(f"{line} {PLAY_AGAIN}", cache=False)
            if not self._wait_again():
                break
        return dict(plays=plays, score=top_score, best=self.state.get("runner_best"))

    def _play_game_sounds(self, timeout: float) -> None:
        try:
            name, t = (self.state.game_sounds.get(timeout=timeout) if timeout
                       else self.state.game_sounds.get_nowait())
        except queue.Empty:
            return
        if self.state.clock() - t <= config.GAME_SOUND_MAX_AGE_S:
            self._sound(name)  # late sounds are dropped so they never lag the action

    def _sound(self, name: str) -> None:
        path = config.SOUNDS_DIR / f"{name}.wav"
        if path.exists():
            self.audio.play_wav(path)

    # Rock, paper, scissors --------------------------------------------------
    def _play_rps(self) -> dict:
        self._game_voice = not self.state.muted and is_online()
        self.state.start_game(G.RPS, "choose")
        self._game_say(RPS_INTRO_VOICE if self._game_voice else RPS_INTRO)
        plays = user_matches = bmo_matches = rounds = 0
        while not self.stop_event.is_set():
            match, quit = G.RpsMatch(), False
            self.state.start_game(G.RPS, "choose")
            misses = 0
            while not match.over and not self.stop_event.is_set():
                self.state.set(game_phase="choose", rps_user="", rps_bmo="", rps_result="")
                self._game_say(RPS_SHOOT)
                pick = self._rps_pick()
                if pick == "quit":
                    quit = True
                    break
                if pick is None:
                    misses += 1
                    if misses >= config.RPS_MAX_MISSES:
                        quit = True  # nobody's playing
                        break
                    self._game_say(RPS_NO_PICK)
                    continue
                misses = 0
                bmo = self.rng.choice(G.MOVES)
                result = match.play(pick, bmo)
                self.state.set(game_phase="reveal", rps_user=pick, rps_bmo=bmo,
                               rps_result=result, rps_user_wins=match.user_wins,
                               rps_bmo_wins=match.bmo_wins)
                self._sound({G.WIN: "win", G.LOSE: "lose"}.get(result, "point"))
                self._game_say(G.result_line(pick, bmo), cache=False)
            rounds += match.rounds
            if quit or self.stop_event.is_set():
                break
            plays += 1
            user_matches += match.winner == "user"
            bmo_matches += match.winner == "bmo"
            self.state.set(game_phase="over")
            self._settle_inputs()
            self._game_say(f"{match.final_line()} {PLAY_AGAIN}", cache=False)
            if not self._wait_again():
                break
        return dict(plays=plays, score=user_matches, rps_user_wins=user_matches,
                    rps_bmo_wins=bmo_matches, rounds=rounds)

    def _rps_pick(self) -> Optional[str]:
        """D-pad / touch pick (left/up/right), or a spoken one when voice works.
        Returns a move, "quit", or None if nothing was picked in time."""
        end = time.monotonic() + config.RPS_MOVE_TIMEOUT_S
        while not self.stop_event.is_set():
            left = end - time.monotonic()
            if left <= 0:
                return None
            name, text = self._game_listen(left)
            if name == "quit":
                return "quit"
            if name in G.BUTTON_MOVES:
                return G.BUTTON_MOVES[name]
            if text:
                if intents.is_stop_game(text):
                    return "quit"
                move = G.parse_move(text)
                if move:
                    return move
            elif name is None and text is None:
                return None  # timed out / nothing heard
            # any other button (red/blue/down) or an unclear word: keep waiting
        return None

    # shared ------------------------------------------------------------------
    def _game_say(self, text: str, cache: bool = True) -> None:
        """Speak a game line that any game button can cut short.

        If the player has already pressed something, BMO skips the line and
        lets the press act at once - nobody wants to wait for "rock, paper,
        scissors, shoot" after they've already picked."""
        self.state.speech_interrupt.clear()
        if not self.state.game_inputs.empty():
            return
        self.say(text, cache=cache, mode=None, interruptible=True)

    def _game_listen(self, timeout: float) -> Tuple[Optional[str], Optional[str]]:
        """Wait for a game button or, when voice is on, a spoken reply -
        whichever comes first. Returns (button_name, None) / (None, text) /
        (None, None) on timeout. Every transcript gets the self-harm check."""
        if not self._game_voice or self.state.muted:
            return self.state.take_game_input(timeout), None
        pending = self.state.take_game_input(0.01)
        if pending:
            return pending, None
        audio, _ = self.audio.record_utterance(
            start_timeout_s=timeout,
            should_stop=lambda: self.state.muted or not self.state.game_inputs.empty())
        pending = self.state.take_game_input(0.01)
        if pending:
            return pending, None
        if audio is None:
            return None, None
        try:
            text = self.stt.transcribe(audio)
        except OfflineError as exc:
            log.warning("%s - game continues on buttons only", exc)
            self.state.set(online=False)
            self._game_voice = False
            return None, ""
        log.info("game heard: %r", text)
        if W.detect_self_harm(text):
            self.state.end_game()
            self.safety()
            raise SafetyStop()
        return None, text

    def _settle_inputs(self) -> None:
        """After a game ends, ignore the frantic presses from the last moment
        so they don't instantly count as "play again"."""
        self.stop_event.wait(0.4)
        self.state.clear_game_inputs()

    def _wait_again(self) -> bool:
        """Game-over screen: any button (or "yes") = again; green / "no" / timeout = stop."""
        end = time.monotonic() + config.GAME_CHOICE_TIMEOUT_S
        while not self.stop_event.is_set():
            left = end - time.monotonic()
            if left <= 0:
                return False
            name, text = self._game_listen(left)
            if name == "quit":
                return False
            if name is not None:
                return True
            if text:
                if intents.is_not_now(text) or intents.is_stop_game(text):
                    return False
                if intents.is_yes(text) or "again" in text.lower():
                    return True
            elif text is None:
                return False  # timed out
        return False


def reading_time(text: str) -> float:
    """Seconds to leave a silent caption up: ~3 words a second, 3-12 s."""
    return min(12.0, max(3.0, len(text.split()) / 3.0))


def re_second(text: str) -> bool:
    """'the second one' when choosing between the two games."""
    return bool(text) and bool(re.search(r"\b(second|2nd|two|kedua)\b", W.normalise(text)))
