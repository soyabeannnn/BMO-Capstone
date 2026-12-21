"""BMO's voice: text -> speakable text -> TTS engine -> "BMO effect" -> mono PCM.

Engines (BMO_TTS_ENGINE):
- ``piper`` (default): Piper neural TTS, fully OFFLINE on the Pi, so speaking
  needs no internet and adds no cloud round-trip. Voice files live in
  models/piper/ (fetch them with tools/get_piper_voice.py).
- ``edge``: Microsoft Edge neural voices via edge-tts, e.g. en-US-AnaNeural, a
  child voice. Closest to BMO out of the box, but online-only and an
  unofficial API that could stop working, so it falls back to Piper.
- ``gtts``: the original Google Translate voice, kept as a last-resort fallback.

Why the effect works the way it does (for the report): BMO sounds small, high
and slightly electronic. We raise the pitch by RESAMPLING (playing the audio
faster), which also shifts the formants up, so the "speaker" sounds physically
smaller and more childlike, unlike a formant-preserving pitch shifter, which
just sounds like an adult singing higher. Resampling also speeds speech up, so
for Piper we ask the model to speak slower first (length_scale) and the two
cancel out to the speed we want. Cheap enough for the Pi: one resample_poly
call plus a few vector ops, no extra libraries.

The robot touch is a light ring modulation (metallic shimmer) plus a
"small console speaker" band-pass. BMO_VOICE_ROBOT=0 turns it off.

Pronunciation: TTS engines spell "BMO" out as "B, M, O". speakable() rewrites
it to "Beemo" (/ˈbiːmoʊ/, "BEE-mo") just before synthesis. On-screen text and
logs keep the real spelling.
"""
from __future__ import annotations

import hashlib
import io
import logging
import re
from fractions import Fraction
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

import config
from hw.audio_io import decode_mp3, load_wav, save_wav

log = logging.getLogger(__name__)


class OfflineError(RuntimeError):
    """TTS could not produce audio (no engine worked)."""


# --------------------------------------------------------------------------
# Pronunciation (pure)
# --------------------------------------------------------------------------
# BMO, bmo, B-MO, B.M.O, B M O ... but not inside other words (e.g. "BMOs" is
# fine, "ABMO" is not touched).
_BMO = re.compile(r"(?<![A-Za-z])B[.\- ]?M[.\- ]?O(?=s?(?![A-Za-z]))", re.IGNORECASE)


def speakable(text: str) -> str:
    """Text as it should be SPOKEN: 'BMO' -> 'Beemo'."""
    return _BMO.sub("Beemo", text)


def split_sentences(text: str, min_chars: int = 20) -> list:
    """Split a reply so its first sentence can be spoken while the rest is
    still being made. Very short sentences ("Yay!") join the next one, so the
    later parts have time to be ready."""
    parts: list = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if parts and len(parts[-1]) < min_chars:
            parts[-1] += " " + s
        elif s:
            parts.append(s)
    return parts or [text]


# --------------------------------------------------------------------------
# BMO effect (pure, numpy/scipy only)
# --------------------------------------------------------------------------
def pitch_ratio(semitones: float) -> float:
    return float(2.0 ** (semitones / 12.0))


def resample_faster(x: np.ndarray, ratio: float) -> np.ndarray:
    """Play `ratio` times faster at the same sample rate: pitch x ratio, length / ratio."""
    if abs(ratio - 1.0) < 1e-3 or len(x) == 0:
        return x.astype(np.float32)
    from scipy.signal import resample_poly
    frac = Fraction(1.0 / ratio).limit_denominator(64)
    return resample_poly(x, frac.numerator, frac.denominator).astype(np.float32)


def robotize(x: np.ndarray, rate: int, amount: float) -> np.ndarray:
    """Light metallic ring-mod shimmer + small-speaker band-pass. amount 0..1."""
    if amount <= 0 or len(x) == 0:
        return x.astype(np.float32)
    from scipy.signal import butter, sosfilt
    amount = min(float(amount), 1.0)
    t = np.arange(len(x), dtype=np.float32) / rate
    ring = x * np.sin(2 * np.pi * config.VOICE_RING_HZ * t, dtype=np.float32)
    y = (1.0 - 0.5 * amount) * x + 0.5 * amount * ring
    lo, hi = 250.0, min(6000.0, rate / 2 - 100)
    sos = butter(2, [lo, hi], btype="bandpass", fs=rate, output="sos")
    y = (1.0 - amount) * y + amount * sosfilt(sos, y)
    return y.astype(np.float32)


def normalise_peak(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x * (peak / m)).astype(np.float32) if m > 1e-6 else x.astype(np.float32)


def bmo_effect(x: np.ndarray, rate: int, pitch_st: float, robot: float) -> np.ndarray:
    """Pitch up by resampling (this also speeds speech up by the same ratio,
    which Piper pre-compensates for), then the robot touch."""
    y = resample_faster(x, pitch_ratio(pitch_st))
    return normalise_peak(robotize(y, rate, robot))


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------
class _Piper:
    def __init__(self, voice: str):
        path = Path(voice)
        if not path.suffix:
            path = config.PIPER_DIR / f"{voice}.onnx"
        if not path.exists():
            raise FileNotFoundError(f"no Piper voice at {path} (run tools/get_piper_voice.py)")
        from piper import PiperVoice
        self.voice = PiperVoice.load(str(path))
        self.name = path.stem

    def synth(self, text: str, length_scale: float) -> Tuple[np.ndarray, int]:
        from piper import SynthesisConfig
        cfg = SynthesisConfig(length_scale=length_scale)
        chunks = list(self.voice.synthesize(text, syn_config=cfg))
        if not chunks:
            return np.zeros(0, np.float32), 22050
        audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
        return audio, chunks[0].sample_rate


def _edge_synth(text: str) -> bytes:
    import asyncio
    import edge_tts

    async def run() -> bytes:
        comm = edge_tts.Communicate(text, config.EDGE_VOICE, rate=config.EDGE_RATE,
                                    pitch=config.EDGE_PITCH)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    data = asyncio.run(asyncio.wait_for(run(), timeout=config.EDGE_TIMEOUT_S))
    if not data:
        raise RuntimeError("edge-tts returned no audio")
    return data


def _gtts_synth(text: str) -> bytes:
    from gtts import gTTS
    buf = io.BytesIO()
    gTTS(text=text, lang=config.TTS_LANG, tld=config.TTS_TLD).write_to_fp(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
class TextToSpeech:
    """BMO's voice. Fixed phrases are cached as WAV so they also work offline."""

    def __init__(self, engine: str = config.TTS_ENGINE, piper_voice: str = config.PIPER_VOICE,
                 pitch_st: float = config.VOICE_PITCH, speed: float = config.VOICE_SPEED,
                 robot: float = config.VOICE_ROBOT):
        self.engine = engine.lower()
        self.piper_voice = piper_voice
        self.pitch_st, self.speed, self.robot = pitch_st, speed, robot
        self._piper: Optional[_Piper] = None
        self._piper_failed = False

    def settings_key(self) -> str:
        voice = {"piper": self.piper_voice, "edge": config.EDGE_VOICE,
                 "gtts": config.TTS_TLD}.get(self.engine, "")
        return (f"{self.engine}|{voice}|{self.pitch_st}|{self.speed}|{self.robot}|"
                f"{config.EDGE_RATE}|{config.EDGE_PITCH}")

    def warm_up(self) -> None:
        """Load the Piper model and run one tiny synthesis now, while the loading
        face shows. The first inference also pays one-off costs (onnxruntime
        graph setup, scipy import) of ~3 s that would otherwise delay BMO's
        first reply."""
        if self.engine in ("piper", "edge") and self._get_piper() is not None:
            try:
                self._via_piper("Hi.")
            except Exception as exc:
                log.warning("Piper warm-up failed: %s", exc)

    def _get_piper(self) -> Optional[_Piper]:
        if self._piper is None and not self._piper_failed:
            try:
                self._piper = _Piper(self.piper_voice)
            except Exception as exc:
                log.warning("Piper unavailable (%s); falling back", exc)
                self._piper_failed = True
        return self._piper

    # -- engines, each returning BMO-processed audio --
    def _via_piper(self, text: str) -> Tuple[np.ndarray, int]:
        piper = self._get_piper()
        if piper is None:
            raise RuntimeError("no Piper voice")
        # Resampling by ratio k makes speech k times faster. Ask Piper for speech
        # k/speed times longer, so the final result is pitch x k at `speed`.
        length_scale = pitch_ratio(self.pitch_st) / self.speed
        audio, rate = piper.synth(text, length_scale)
        return bmo_effect(audio, rate, self.pitch_st, self.robot), rate

    def _via_mp3(self, data: bytes, pitch_st: float) -> Tuple[np.ndarray, int]:
        # No speed control here: the pitch shift also speeds speech up by the
        # same ratio. Fine for the gTTS fallback; edge uses pitch_st=0.
        mono, rate = decode_mp3(data)
        return bmo_effect(mono, rate, pitch_st, self.robot), rate

    def _render(self, text: str) -> Tuple[np.ndarray, int]:
        spoken = speakable(text)
        order = {"piper": ["piper", "gtts"], "edge": ["edge", "piper", "gtts"],
                 "gtts": ["gtts"]}.get(self.engine, ["piper", "gtts"])
        errors = []
        for eng in order:
            try:
                if eng == "piper":
                    return self._via_piper(spoken)
                if eng == "edge":
                    # Ana is already a child voice: its own pitch/rate settings do
                    # the work, so no resample pitch shift (pitch_st=0), robot only.
                    return self._via_mp3(_edge_synth(spoken), 0.0)
                return self._via_mp3(_gtts_synth(spoken), self.pitch_st)
            except Exception as exc:
                errors.append(f"{eng}: {exc}")
                log.warning("TTS engine %s failed: %s", eng, exc)
        raise OfflineError("TTS failed: " + "; ".join(errors))

    def synth(self, text: str, cache: bool = False) -> Tuple[np.ndarray, int]:
        key = hashlib.sha1(f"{self.settings_key()}|{text}".encode()).hexdigest()
        path = config.TTS_CACHE_DIR / f"{key}.wav"
        if path.exists():
            return load_wav(path)
        mono, rate = self._render(text)
        if cache:
            save_wav(path, mono, rate)
        return mono, rate
