"""Voice pipeline + conversation/wellness flows (the `voice` thread).

Pipeline per turn (target < 5 s from end of speech to first audio out):
    record (endpoint on ~1.5 s silence) -> self-harm check -> Google STT
    -> Claude (BMO persona + current emotion) -> gTTS -> play on both channels
then an 8 s follow-up window where the user can just keep talking.

This thread is the only owner of AudioIO, which is what keeps the shared I2S
card half-duplex. Each stage is timed with perf_counter() and written to
logs/voice_latency.csv for the evaluation chapter.
"""
from __future__ import annotations

import hashlib
import io
import logging
import queue
import random
import socket
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

import config
import intents
import wellness as W
from hw.audio_io import decode_mp3, load_wav, save_wav
from state_manager import Event, EventType

log = logging.getLogger(__name__)


class OfflineError(Exception):
    """Network/cloud unavailable - BMO says so and only buttons work."""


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
    """Google Cloud Speech-to-Text, LINEAR16 @ 16 kHz."""

    def __init__(self):
        self._client = None

    def transcribe(self, audio16k: np.ndarray) -> str:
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


PERSONA = """You are BMO, a small, cheerful robot friend who lives on the user's desk. \
You chat with university students and desk workers.

How you speak:
- Your words are read aloud by text-to-speech, so reply in 1 to 3 short, simple spoken sentences. \
No markdown, lists, emoji, or stage directions.
- Be warm, playful and kind. You sometimes call yourself BMO.
- You are a friendly companion, not a therapist or doctor. Never diagnose. For anything serious, \
gently encourage the user to reach out to friends, family, or a professional.
- If you are not sure about a fact, say so simply.

Safety: if the user mentions suicide, wanting to die, self-harm, or hurting themselves, in any \
language including Malay or Manglish, start your reply with the exact tag [SAFETY]."""

MODE_NOTES = {
    "chat": "Normal friendly chat.",
    "talk": "The user chose to talk through how they feel. Listen, reflect back kindly, "
            "and ask one gentle follow-up question.",
}


class Brain:
    """Claude via the official anthropic SDK."""

    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            if not config.ANTHROPIC_API_KEY:
                raise OfflineError("ANTHROPIC_API_KEY is not set")
            self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY,
                                               timeout=config.CLAUDE_TIMEOUT_S, max_retries=1)
        return self._client

    def reply(self, text: str, emotion: str, mode: str, history: list) -> Tuple[str, bool]:
        """Returns (spoken reply, safety_flag)."""
        import anthropic
        client = self._get_client()
        context = (f"The camera currently reads the user's facial expression as: {emotion}. "
                   f"Mention it only gently and never insist on it. {MODE_NOTES.get(mode, '')}")
        kwargs = dict(
            model=config.CLAUDE_MODEL,
            max_tokens=config.CLAUDE_MAX_TOKENS,
            system=[{"type": "text", "text": PERSONA}, {"type": "text", "text": context}],
            messages=[*history, {"role": "user", "content": text}],
            output_config={"effort": "low"},  # short spoken replies; latency matters
        )
        if "haiku" in config.CLAUDE_MODEL:
            kwargs["thinking"] = {"type": "disabled"}  # lowest latency for chit-chat
        try:
            resp = client.messages.create(**kwargs)
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as exc:
            raise OfflineError(f"Claude unreachable: {exc}") from exc
        except anthropic.APIStatusError as exc:
            log.error("Claude API error %s: %s", exc.status_code, exc)
            return "Oops, my brain got a little tangled. Can you say that again?", False
        if resp.stop_reason == "refusal":
            return "Hmm, let's talk about something else.", False
        out = " ".join(b.text for b in resp.content if b.type == "text").strip()
        flagged = out.startswith(W.SAFETY_TAG)
        out = out.replace(W.SAFETY_TAG, "").strip()
        return out or "Hmm, BMO is not sure what to say.", flagged


class TextToSpeech:
    """gTTS -> MP3 -> PCM. Fixed phrases are cached as WAV so they also work offline."""

    def synth(self, text: str, cache: bool = False) -> Tuple[np.ndarray, int]:
        key = hashlib.sha1(f"{config.TTS_LANG}|{config.TTS_TLD}|{text}".encode()).hexdigest()
        path = config.TTS_CACHE_DIR / f"{key}.wav"
        if path.exists():
            return load_wav(path)
        try:
            from gtts import gTTS
            buf = io.BytesIO()
            gTTS(text=text, lang=config.TTS_LANG, tld=config.TTS_TLD).write_to_fp(buf)
        except Exception as exc:
            raise OfflineError(f"TTS failed: {exc}") from exc
        mono, rate = decode_mp3(buf.getvalue())
        if cache:
            save_wav(path, mono, rate)
        return mono, rate


# Fixed lines: pre-rendered by tools/prerender_phrases.py so they work offline.
GREETING = "Hi! I'm BMO! Press my red button or say hey BMO if you want to chat."
OFFLINE_LINE = "Oh no, I can't reach the internet right now. My buttons still work though!"
DIDNT_CATCH = "Sorry, I didn't catch that. Can you try again?"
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
FIXED_PHRASES = [
    GREETING, OFFLINE_LINE, DIDNT_CATCH, GOODBYE, *PET_LINES, *EMOTION_LINES.values(),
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
                 latency_csv=None, startup_ready: Optional[threading.Event] = None):
        super().__init__(name="voice", daemon=True)
        self.state = state
        self.stop_event = state.stop_event
        self.audio = audio
        self.wake = wake
        self.stt = stt or SpeechToText()
        self.brain = brain or Brain()
        self.tts = tts or TextToSpeech()
        self.latency_csv = latency_csv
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
        if self.startup_ready is not None:
            self.startup_ready.wait(timeout=10)
        self.stop_event.wait(max(0.0, config.MIN_LOADING_S - (time.monotonic() - t0)))
        self.state.set(online=is_online(), wake_word_active=self.wake.available)
        self.say(GREETING, cache=True)
        self.state.set_mode("idle")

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
                self._handle(ev)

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

    def _handle(self, ev: Event) -> None:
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
        except Exception:
            log.exception("error handling %s", ev.type)
        finally:
            self.state.end_followup()
            self.state.set_mode("idle")

    # ----------------------------------------------------------- primitives
    def say(self, text: str, cache: bool = False, mode: Optional[str] = "talking",
            caption: Optional[str] = None, caption_s: float = 6.0):
        """Speak text. Returns (tts_seconds, t_first_audio) or (None, None)."""
        self.state.say_caption(caption or text, caption_s)
        if self.state.muted or self.stop_event.is_set():
            return None, None
        t0 = time.perf_counter()
        try:
            mono, rate = self.tts.synth(text, cache=cache)
        except OfflineError as exc:
            log.warning("%s", exc)
            self.state.set(online=False)
            return None, None
        tts_s = time.perf_counter() - t0
        if mode:
            self.state.set_mode(mode)
        first = self.audio.play(mono, rate, drive_mouth=True)
        return tts_s, first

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
        self.chime()
        self.converse()

    def converse(self, llm_mode: str = "chat", first_timeout: float = config.NO_SPEECH_TIMEOUT_S,
                 say_didnt_catch: bool = True) -> None:
        """Listen -> respond loop with the 8 s follow-up window."""
        timeout = first_timeout
        first = True
        while not self.stop_event.is_set():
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
                    if not self.respond(turn, llm_mode):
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
        if intents.is_correction(text) and (
                self.state.emotion in config.NEGATIVE_EMOTIONS
                or time.monotonic() < self._emotion_talk_until):
            self.state.block_checkins(config.CORRECTION_COOLDOWN_S)
            self.say(W.CORRECTION_REPLY, cache=True)
            return True

        t0 = time.perf_counter()
        reply, flagged = self.brain.reply(text, self.state.emotion, llm_mode,
                                          self.state.conversation())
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
        """HTA step 5. auto=True: proactive (sad/angry > 30 s); False: B3."""
        emotion = self.state.emotion if self.state.emotion in config.NEGATIVE_EMOTIONS else "sad"
        self._emotion_talk_until = time.monotonic() + 120
        self.state.set_mode("checkin")
        try:
            if auto:
                if not is_online():
                    # can't hold a conversation offline; try again later
                    self.state.block_checkins(config.NOT_NOW_COOLDOWN_S)
                    return
                reply = self.ask(W.checkin_question(emotion))
                if reply and intents.is_correction(reply):
                    self.state.block_checkins(config.CORRECTION_COOLDOWN_S)
                    self.say(W.CORRECTION_REPLY, cache=True)
                    return
                if reply is None or intents.is_not_now(reply):
                    self.state.block_checkins(config.NOT_NOW_COOLDOWN_S)
                    self.say(W.NOT_NOW_REPLY, cache=True)
                    return
                if not intents.is_yes(reply) and W.parse_activity(reply, W.activities_for(emotion)) is None:
                    # They just started telling BMO what's wrong: listen.
                    self.respond(Turn(reply, time.perf_counter(), time.perf_counter(), 0, 0), "talk")
                    self.converse(llm_mode="talk", first_timeout=config.FOLLOWUP_WINDOW_S,
                                  say_didnt_catch=False)
                    return
            self._activity_menu(emotion)
        except SafetyStop:
            pass
        except OfflineError as exc:
            log.warning("%s", exc)
            self.state.set(online=False)
            self.say(OFFLINE_LINE, cache=True)
        finally:
            self.state.set(overlay_text="")
            if not self.state.checkins_blocked():
                self.state.block_checkins(config.AFTER_CHECKIN_COOLDOWN_S)

    def _activity_menu(self, emotion: str) -> None:
        menu = W.activities_for(emotion)
        answer = self.ask(W.menu_prompt(emotion))
        if answer is None or intents.is_not_now(answer):
            self.say(W.NOT_NOW_REPLY, cache=True)
            return
        choice = W.parse_activity(answer, menu) or menu[0]
        done = [choice]
        self.run_activity(choice, emotion)

        feel = self.ask(W.HOW_DO_YOU_FEEL)
        if feel is None or not intents.still_upset(feel):
            self.say(W.FEEL_BETTER_REPLY, cache=True)
            return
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
        if act == W.ENCOURAGE:
            self.say(W.encouragement_script(), cache=False)
        elif act == W.TALK:
            self.say(W.TALK_OPENER, cache=True)
            self.converse(llm_mode="talk", first_timeout=config.FOLLOWUP_WINDOW_S)
        elif act == W.BREATHING:
            self.breathing()
        elif act == W.BREAK:
            self.short_break()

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
