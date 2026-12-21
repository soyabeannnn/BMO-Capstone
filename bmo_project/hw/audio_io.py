"""Audio capture + playback for BMO.

Hardware quirks are fixed here in software (project decision):
- Capture: the INMP441 is on the LEFT channel of a 2 ch / 48 kHz / S32_LE
  stream. We keep channel 0, apply a gain, resample 48 k -> 16 k int16 mono
  for STT and the wake word, and run an 80 Hz low-cut that removes the mic's
  start-up DC drift (which otherwise looked like loud "speech" for ~1.5 s
  after every time the mic opened, and made BMO deaf to normal voices).
- Playback: the I2S amp only plays the RIGHT channel, so every sound is mono
  duplicated onto BOTH channels. Never output left-only.
- Volume is software (sample scaling), not an ALSA mixer.
- Mic and amp share one I2S card and full duplex is unverified, so this class
  is the single owner of the card and is half-duplex: capture is closed
  before anything is played (this also stops BMO waking itself up).

The pure conversion helpers at the top are unit-tested in tests/.
"""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
import threading
import time
import wave
from collections import deque
from math import gcd
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple

import numpy as np

import config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Pure conversion helpers
# --------------------------------------------------------------------------
def to_float(x: np.ndarray) -> np.ndarray:
    """Any PCM dtype -> float32 in [-1, 1]."""
    if x.dtype == np.int32:
        return (x.astype(np.float32) / 2**31).astype(np.float32)
    if x.dtype == np.int16:
        return x.astype(np.float32) / 32768.0
    return x.astype(np.float32)


def float_to_int16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(x) == 0:
        return x.astype(np.float32)
    from scipy.signal import resample_poly  # lazy: scipy import is slow
    g = gcd(src_rate, dst_rate)
    return resample_poly(x, dst_rate // g, src_rate // g).astype(np.float32)


def capture_to_16k(block: np.ndarray, gain: float = config.MIC_GAIN,
                   channel: int = config.MIC_CHANNEL,
                   src_rate: int = config.HW_SAMPLE_RATE) -> np.ndarray:
    """Raw capture block (frames x channels, int32) -> int16 mono 16 kHz."""
    if block.ndim == 2:
        ch = channel if block.shape[1] > channel else 0
        mono = block[:, ch]
    else:
        mono = block
    f = to_float(mono) * gain
    f = resample(f, src_rate, config.STT_SAMPLE_RATE)
    return float_to_int16(f)


def mono_to_stereo(mono: np.ndarray) -> np.ndarray:
    """(n,) -> (n, 2) with the same samples on L and R (amp hears R only)."""
    mono = np.asarray(mono).reshape(-1)
    return np.repeat(mono[:, None], 2, axis=1)


def volume_gain(volume_pct: float) -> float:
    """0-100 % -> linear gain. Squared so the steps sound even to the ear."""
    v = max(0.0, min(100.0, float(volume_pct))) / 100.0
    return v * v


def boost_quiet_speech(x: np.ndarray, max_boost: float = 8.0,
                       target_peak: float = 0.6) -> np.ndarray:
    """Raise a quiet int16 recording so its loudest part reaches target_peak
    of full scale (never more than max_boost times, never quieter). Speech
    recognition copes far better with a normal-level voice than a faint one."""
    if len(x) == 0:
        return x
    peak = float(np.max(np.abs(x.astype(np.int32))))
    if peak <= 0:
        return x
    gain = min(max_boost, target_peak * 32767 / peak)
    if gain <= 1.0:
        return x
    return np.clip(np.round(x.astype(np.float64) * gain), -32768, 32767).astype(np.int16)


def rms_int16(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


# --------------------------------------------------------------------------
# File / codec helpers
# --------------------------------------------------------------------------
def load_wav(path: Path) -> Tuple[np.ndarray, int]:
    """WAV -> (float32 mono, rate). Multi-channel files are averaged."""
    with wave.open(str(path), "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width in (2, 4):
        data = to_float(np.frombuffer(raw, dtype=np.int16 if width == 2 else np.int32))
    else:
        raise ValueError(f"unsupported WAV sample width {width} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data.astype(np.float32), rate


def save_wav(path: Path, mono: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = mono if mono.dtype == np.int16 else float_to_int16(mono)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def decode_mp3(data: bytes) -> Tuple[np.ndarray, int]:
    """MP3 bytes (gTTS) -> float32 mono. Uses ffmpeg (apt on the Pi), falls
    back to pygame's decoder on laptops without ffmpeg."""
    rate = 24_000
    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le",
             "-ac", "1", "-ar", str(rate), "pipe:1"],
            input=data, capture_output=True, timeout=10, check=True)
        return to_float(np.frombuffer(proc.stdout, dtype=np.int16)), rate
    import pygame  # fallback
    if not pygame.mixer.get_init():
        pygame.mixer.init(frequency=rate, size=-16, channels=1)
    snd = pygame.mixer.Sound(file=io.BytesIO(data))
    arr = pygame.sndarray.array(snd)
    freq, _, chans = pygame.mixer.get_init()
    if arr.ndim == 2:
        arr = arr.mean(axis=1).astype(np.int16)
    return to_float(arr), freq


# --------------------------------------------------------------------------
# Endpointing (pure, testable)
# --------------------------------------------------------------------------
class Endpointer:
    """Energy-based end-of-speech detection on 16 kHz int16 frames.

    Feed fixed-size frames; ``feed`` returns "wait" | "speech" | "done" |
    "timeout". The first ~0.3 s calibrates the noise floor.
    """

    def __init__(self, frame_s: float = config.FRAME_MS / 1000,
                 start_timeout_s: float = config.NO_SPEECH_TIMEOUT_S,
                 silence_end_s: float = config.SILENCE_END_S,
                 max_s: float = config.MAX_RECORD_S,
                 rms_min: float = config.SPEECH_RMS_MIN,
                 noise_factor: float = config.SPEECH_NOISE_FACTOR):
        self.frame_s = frame_s
        self.start_timeout_s = start_timeout_s
        self.silence_end_s = silence_end_s
        self.max_s = max_s
        self.rms_min = rms_min
        self.noise_factor = noise_factor
        self.elapsed = 0.0
        self.silence = 0.0
        self.loud_run = 0
        self.started = False
        self._calib: list = []
        self.threshold = rms_min
        self.loudest = 0.0   # for the "nothing heard" log line

    def feed(self, frame: np.ndarray) -> str:
        self.elapsed += self.frame_s
        level = rms_int16(frame)
        self.loudest = max(self.loudest, level)
        if not self.started and self.elapsed <= 0.3:
            self._calib.append(level)
            noise = float(np.median(self._calib))
            # cap so a user who talks immediately doesn't deafen us
            self.threshold = max(self.rms_min, min(noise * self.noise_factor, self.rms_min * 4))
        loud = level > self.threshold
        if not self.started:
            self.loud_run = self.loud_run + 1 if loud else 0
            if self.loud_run >= 3:  # ~90 ms of sound, ignores clicks
                self.started = True
                self.silence = 0.0
                return "speech"
            if self.elapsed >= self.start_timeout_s:
                return "timeout"
            return "wait"
        self.silence = 0.0 if loud else self.silence + self.frame_s
        if self.silence >= self.silence_end_s or self.elapsed >= self.max_s:
            return "done"
        return "speech"


class LowCut:
    """Streaming high-pass filter for 16 kHz int16 audio (state kept between
    blocks, reset whenever the mic is reopened). ``hz=0`` passes audio through."""

    def __init__(self, hz: float, rate: int):
        self.sos = None
        if hz > 0:
            from scipy.signal import butter
            self.sos = butter(2, hz, "highpass", fs=rate, output="sos")
        self.reset()

    def reset(self) -> None:
        self.zi = None if self.sos is None else np.zeros((self.sos.shape[0], 2))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.sos is None or len(x) == 0:
            return x
        from scipy.signal import sosfilt
        y, self.zi = sosfilt(self.sos, x.astype(np.float64), zi=self.zi)
        return np.clip(np.round(y), -32768, 32767).astype(np.int16)


# --------------------------------------------------------------------------
# Device owner
# --------------------------------------------------------------------------
def _find_device(kind: str) -> Optional[int]:
    """Pick the PortAudio device for the googlevoicehat card (by name)."""
    import sounddevice as sd
    want_in = kind == "input"
    override = config.AUDIO_DEVICE_OVERRIDE
    if override.isdigit():
        return int(override)
    hints = (override,) if override else (config.AUDIO_DEVICE_HINTS if config.IS_PI else ())
    if not hints:
        return None  # laptop: system default
    for idx, dev in enumerate(sd.query_devices()):
        chans = dev["max_input_channels"] if want_in else dev["max_output_channels"]
        if chans > 0 and any(h.lower() in dev["name"].lower() for h in hints):
            return idx
    log.warning("no %s device matching %s; using default. Devices:\n%s",
                kind, hints, sd.query_devices())
    return None


class AudioIO:
    """Single owner of the sound card. All methods are called from the voice
    thread; the lock is there so a stray call from elsewhere stays safe."""

    def __init__(self, state, stop_event: Optional[threading.Event] = None):
        import sounddevice as sd  # lazy: tests import this module without it
        self._sd = sd
        self.state = state
        self.stop_event = stop_event or threading.Event()
        self._lock = threading.RLock()
        self._in_stream = None
        self._out_stream = None  # speaker opened ahead of time, not playing yet
        self._abort_playback = threading.Event()
        self._lowcut = LowCut(config.MIC_LOWCUT_HZ, config.STT_SAMPLE_RATE)
        self.in_device = _find_device("input")
        self.out_device = _find_device("output")
        log.info("audio devices: in=%s out=%s", self.in_device, self.out_device)

    # ------------------------------------------------------------- capture
    def _open_capture(self) -> None:
        if self._in_stream is not None:
            return
        self._drop_prepared()  # half-duplex: never hold the speaker while recording
        self._in_stream = self._sd.InputStream(
            device=self.in_device, channels=config.CAPTURE_CHANNELS,
            samplerate=config.HW_SAMPLE_RATE, dtype="int32", blocksize=0)
        self._in_stream.start()
        self._lowcut.reset()
        settle = int(config.MIC_SETTLE_S * config.HW_SAMPLE_RATE)
        if settle:  # the very first samples are the worst of the start-up drift
            self._in_stream.read(settle)

    def close_capture(self) -> None:
        with self._lock:
            if self._in_stream is not None:
                try:
                    self._in_stream.stop()
                    self._in_stream.close()
                except Exception as exc:
                    log.debug("closing capture: %s", exc)
                self._in_stream = None

    def read16k(self, n_samples: int) -> np.ndarray:
        """Blocking read of n samples of 16 kHz int16 mono."""
        ratio = config.HW_SAMPLE_RATE // config.STT_SAMPLE_RATE
        with self._lock:
            self._open_capture()
            block, overflowed = self._in_stream.read(n_samples * ratio)
        if overflowed:
            log.debug("capture overflow")
        return self._lowcut(capture_to_16k(block))

    def record_utterance(self, start_timeout_s: float = config.NO_SPEECH_TIMEOUT_S,
                         should_stop: Callable[[], bool] = lambda: False
                         ) -> Tuple[Optional[np.ndarray], float]:
        """Record until ~1.5 s of silence. Returns (audio or None, t_end).

        ``t_end`` is perf_counter() at the end of speech, used for the
        end-to-end latency metric. None means nobody spoke (or we were
        stopped/muted).
        """
        frame_n = int(config.STT_SAMPLE_RATE * config.FRAME_MS / 1000)
        ep = Endpointer(start_timeout_s=start_timeout_s)
        preroll: deque = deque(maxlen=10)  # keep ~300 ms before speech starts
        frames: list = []
        waited: list = []  # debug copy of a failed attempt (SAVE_HEARD_AUDIO)
        last_loud_t = time.perf_counter()
        while True:
            if should_stop() or self.stop_event.is_set():
                return None, time.perf_counter()
            chunk = self.read16k(frame_n * 3)
            for i in range(3):
                frame = chunk[i * frame_n:(i + 1) * frame_n]
                status = ep.feed(frame)
                if status == "wait":
                    preroll.append(frame)
                    if config.SAVE_HEARD_AUDIO:
                        waited.append(frame)
                    continue
                if status == "timeout":
                    # logged so "BMO can't hear me" can be diagnosed from the
                    # log: was the voice below the bar, or was nothing there?
                    noise = float(np.median(ep._calib)) if ep._calib else 0.0
                    log.info("no speech heard: bar %.0f, loudest %.0f, room %.0f (RMS)",
                             ep.threshold, ep.loudest, noise)
                    if config.SAVE_HEARD_AUDIO and waited:
                        save_wav(config.LOG_DIR / "heard" /
                                 time.strftime("nospeech-%Y%m%d-%H%M%S.wav"),
                                 np.concatenate(waited), config.STT_SAMPLE_RATE)
                    return None, time.perf_counter()
                if not frames:
                    frames.extend(preroll)
                frames.append(frame)
                if ep.silence == 0.0:
                    last_loud_t = time.perf_counter()
                if status == "done":
                    audio = np.concatenate(frames)
                    # trim most of the trailing silence (keep 0.3 s)
                    trim = int(max(0.0, ep.silence - 0.3) * config.STT_SAMPLE_RATE)
                    if trim:
                        audio = audio[:-trim]
                    return audio, last_loud_t

    # ------------------------------------------------------------ playback
    def _open_speaker(self):
        if self.out_device is None and config.IS_PI:
            # The card's playback side can be busy at start-up (PipeWire held
            # it), so PortAudio listed it with 0 outputs. Look again now:
            # PortAudio caches its device list until it is re-initialised.
            # Safe here: playback runs only while capture is closed (half-duplex).
            try:
                self._sd._terminate()
                self._sd._initialize()
                self.in_device = _find_device("input")
                self.out_device = _find_device("output")
                log.info("audio devices re-checked: in=%s out=%s", self.in_device, self.out_device)
            except Exception as exc:
                log.warning("re-checking audio devices failed: %s", exc)
        return self._sd.OutputStream(device=self.out_device,
                                     channels=config.PLAYBACK_CHANNELS,
                                     samplerate=config.HW_SAMPLE_RATE, dtype="float32")

    def prepare_playback(self) -> None:
        """Open the speaker in the background while Claude is thinking.
        Opening it took ~0.7 s on the test laptop, right before BMO spoke."""
        threading.Thread(target=self._prepare, name="speaker-open", daemon=True).start()

    def _prepare(self) -> None:
        with self._lock:
            if (self._out_stream is not None or self.state.muted or self.stop_event.is_set()):
                return
            self.close_capture()
            try:
                self._out_stream = self._open_speaker()
            except Exception as exc:  # play() tries again and reports it
                log.debug("speaker not ready yet: %s", exc)

    def _take_prepared(self):
        out, self._out_stream = self._out_stream, None
        return out

    def _drop_prepared(self) -> None:
        out = self._take_prepared()
        if out is not None:
            out.close()

    def stop_playback(self) -> None:
        self._abort_playback.set()

    def _should_stop(self, interruptible: bool = False) -> bool:
        if interruptible:
            interrupt = getattr(self.state, "speech_interrupt", None)
            if interrupt is not None and interrupt.is_set():
                return True  # a game button was pressed: stop talking, act now
        return (self._abort_playback.is_set() or self.state.muted
                or self.stop_event.is_set())

    def play(self, mono: np.ndarray, rate: int, drive_mouth: bool = False,
             interruptible: bool = False) -> Optional[float]:
        """Play float mono audio on both channels at the current volume.

        Returns perf_counter() of the first written block (for latency logs),
        or None if nothing was played (muted / empty / aborted early).
        """
        if len(mono) == 0:
            return None
        return self.play_stream([(mono, rate)], drive_mouth=drive_mouth,
                                interruptible=interruptible)

    def play_stream(self, parts: Iterable[Tuple[np.ndarray, int]],
                    drive_mouth: bool = False, interruptible: bool = False) -> Optional[float]:
        """Play (mono, rate) parts back to back on one open stream. ``parts``
        may be a generator that is still making the later parts (BMO speaks its
        first sentence while the rest is synthesised). Returns like play().
        ``interruptible`` lets a game button press (state.speech_interrupt)
        cut the playback short."""
        if self.state.muted:
            return None
        with self._lock:
            self.close_capture()  # half-duplex: never capture while speaking
            self._abort_playback.clear()
            first_t = None
            block = config.PLAYBACK_BLOCK
            try:
                with self._take_prepared() or self._open_speaker() as out:
                    for mono, rate in parts:
                        voice = resample(to_float(mono), rate, config.HW_SAMPLE_RATE)
                        stereo = mono_to_stereo(voice * volume_gain(self.state.volume)
                                                ).astype(np.float32)
                        for start in range(0, len(stereo), block):
                            if self._should_stop(interruptible):
                                return first_t
                            chunk = stereo[start:start + block]
                            if drive_mouth:
                                # measured BEFORE the volume, so the mouth moves
                                # the same at 20 % as at 100 %
                                v = voice[start:start + block]
                                level = float(np.sqrt(np.mean(v ** 2))) if len(v) else 0.0
                                self.state.set_mouth_level(min(1.0, level * 6.0))
                            out.write(np.ascontiguousarray(chunk))
                            if first_t is None:
                                first_t = time.perf_counter()
                        if drive_mouth:
                            self.state.set_mouth_level(0.0)  # closed if the next part is late
            except Exception as exc:
                log.error("playback failed: %s", exc)
            finally:
                if drive_mouth:
                    self.state.set_mouth_level(0.0)
            return first_t

    def play_wav(self, path: Path, drive_mouth: bool = False) -> Optional[float]:
        """Play a sound file. WAV is read directly; MP3/OGG/etc. are decoded
        with ffmpeg (or pygame on laptops without ffmpeg)."""
        try:
            if Path(path).suffix.lower() == ".wav":
                mono, rate = load_wav(path)
            else:
                mono, rate = decode_mp3(Path(path).read_bytes())
        except Exception as exc:
            log.warning("cannot load %s: %s", path, exc)
            return None
        return self.play(mono, rate, drive_mouth=drive_mouth)

    def close(self) -> None:
        self.stop_playback()
        with self._lock:
            self._drop_prepared()
        self.close_capture()
