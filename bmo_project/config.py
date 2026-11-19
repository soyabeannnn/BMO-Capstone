"""All BMO constants in one place.

Everything that might need tuning on the real hardware (pins, thresholds,
device names, model ids) lives here so nothing is buried inside a module.
Values that differ per machine come from environment variables / `.env`.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is optional so tests run without it
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# --------------------------------------------------------------------------
# Run mode
# --------------------------------------------------------------------------
HW_MODE = os.getenv("BMO_HW", "laptop").strip().lower()  # "pi" | "laptop"
IS_PI = HW_MODE == "pi"

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ASSETS_DIR = BASE_DIR / "assets"
FACES_DIR = ASSETS_DIR / "faces"
SOUNDS_DIR = ASSETS_DIR / "sounds"
MODELS_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
DATA_DIR = BASE_DIR / "data"                  # persisted settings (gitignored)
TTS_CACHE_DIR = BASE_DIR / "cache" / "tts"    # rendered TTS phrases (offline reuse)
SETTINGS_FILE = DATA_DIR / "settings.json"

EMOTION_MODEL_PATH = Path(os.getenv("BMO_EMOTION_MODEL", MODELS_DIR / "emotion_model.tflite"))
# Written by training/train_fer.py next to the model: labels + normalisation.
EMOTION_MODEL_META = EMOTION_MODEL_PATH.with_suffix(".json")
WAKE_WORD_MODEL_PATH = Path(os.getenv("BMO_WAKE_MODEL", MODELS_DIR / "hey_bmo.onnx"))

# --------------------------------------------------------------------------
# GPIO (BCM numbers). Do NOT use 0/1 (HAT ID), 2/3 (PiSugar I2C),
# 12/13 (old PWM audio), 16 (amp enable), 18-21 (I2S).
# --------------------------------------------------------------------------
BUTTON_PINS = {
    "B1": 17,  # red big      -> talk
    "B2": 27,  # d-pad right  -> show emotion
    "B3": 22,  # blue big     -> wellness tip
    "B4": 23,  # d-pad left   -> face on/off
    "B5": 24,  # d-pad up     -> volume +
    "B6": 25,  # d-pad down   -> volume -
    "B7": 26,  # green big    -> mute
}
PET_PIN = 4                 # TTP223, push-pull, HIGH while touched
BUTTON_ACTIVE_HIGH = _env_bool("BMO_BUTTON_ACTIVE_HIGH", True)  # not yet confirmed with a meter
BUTTON_BOUNCE_S = 0.05
VOLUME_REPEAT_DELAY_S = 0.5   # hold B5/B6 this long to start auto-repeat
VOLUME_REPEAT_EVERY_S = 0.25

# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------
# ALSA name of the card (googlevoicehat overlay). PortAudio does not take ALSA
# strings directly, so we pick the PortAudio device whose name contains one of
# these fragments. BMO_AUDIO_DEVICE overrides with an index or name fragment.
ALSA_DEVICE = "plughw:CARD=sndrpigooglevoi,DEV=0"
AUDIO_DEVICE_HINTS = ("sndrpigooglevoi", "googlevoicehat", "voicehat")
AUDIO_DEVICE_OVERRIDE = os.getenv("BMO_AUDIO_DEVICE", "")

HW_SAMPLE_RATE = 48_000          # card native rate (verified)
CAPTURE_CHANNELS = 2 if IS_PI else 1
MIC_CHANNEL = 0                   # INMP441 L/R tied to GND -> LEFT channel
MIC_GAIN = _env_float("BMO_MIC_GAIN", 0.4 if IS_PI else 1.0)  # INMP441 is loud
STT_SAMPLE_RATE = 16_000
PLAYBACK_CHANNELS = 2             # always duplicate mono to both (amp hears RIGHT only)
PLAYBACK_BLOCK = 1024             # frames per write; small so mute/stop is quick

DEFAULT_VOLUME = 70               # percent, persisted in settings.json
VOLUME_STEP = 10

# Endpointing (energy based)
FRAME_MS = 30
SILENCE_END_S = 1.5               # stop recording after this much silence
MAX_RECORD_S = 15.0
NO_SPEECH_TIMEOUT_S = 5.0         # nothing said after the chime
SPEECH_RMS_MIN = 500.0            # int16 RMS floor treated as speech
SPEECH_NOISE_FACTOR = 3.0         # or this many times the measured noise floor

# --------------------------------------------------------------------------
# Emotion
# --------------------------------------------------------------------------
CAMERA_SIZE = (640, 480)
EMOTION_FPS = 5.0
SMOOTHING_WINDOW = 5
NO_FACE_NEUTRAL_S = 5.0
FACE_MIN_CONFIDENCE = 0.5
FACE_MARGIN = 0.15                # extra crop around the detected box
# FER2013 index order -> app labels (check against the model in use!)
FER_LABELS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
NEGATIVE_EMOTIONS = ("sad", "angry")   # HTA: proactive check-in only for these

# --------------------------------------------------------------------------
# Conversation / wellness timings
# --------------------------------------------------------------------------
CHECKIN_AFTER_S = 30.0            # sad/angry must persist this long
CORRECTION_COOLDOWN_S = 10 * 60   # "I'm just tired"
NOT_NOW_COOLDOWN_S = 15 * 60      # "Not now"
AFTER_CHECKIN_COOLDOWN_S = 15 * 60  # don't nag right after a completed check-in
FOLLOWUP_WINDOW_S = 8.0
WAKE_RESPONSE_S = 2.0
CONVERSATION_TURNS_KEPT = 6       # user+assistant pairs sent to Claude
BREAK_SECONDS = 60
BREATHING_PATTERN = (("Breathe in", 4.0), ("Hold", 2.0), ("Breathe out", 6.0))
BREATHING_CYCLES = 3
PET_COOLDOWN_S = 4.0
PET_FACE_S = 2.0
EVENT_MAX_AGE_S = 6.0             # presses older than this (BMO was busy) are dropped

# --------------------------------------------------------------------------
# Cloud
# --------------------------------------------------------------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY") or ""
CLAUDE_MODEL = os.getenv("BMO_CLAUDE_MODEL", "claude-haiku-5-5")
CLAUDE_MAX_TOKENS = 200
CLAUDE_TIMEOUT_S = 8.0
STT_LANGUAGE = os.getenv("BMO_STT_LANGUAGE", "en-US")
STT_ALT_LANGUAGES = [s for s in os.getenv("BMO_STT_ALT_LANGUAGES", "en-MY,ms-MY").split(",") if s]
STT_TIMEOUT_S = 6.0
TTS_LANG = "en"
TTS_TLD = os.getenv("BMO_TTS_TLD", "com")
ONLINE_CHECK_HOST = ("8.8.8.8", 53)
ONLINE_CHECK_TTL_S = 5.0

# --------------------------------------------------------------------------
# Wake word
# --------------------------------------------------------------------------
WAKE_WORD_ENABLED = _env_bool("BMO_WAKE_WORD", True)  # auto-disables if model missing
WAKE_WORD_THRESHOLD = _env_float("BMO_WAKE_THRESHOLD", 0.5)
WAKE_CHUNK = 1280                 # 80 ms @ 16 kHz, what openWakeWord expects

# --------------------------------------------------------------------------
# Display
# --------------------------------------------------------------------------
SCREEN_SIZE = (800, 480)
FPS = 30
FULLSCREEN = _env_bool("BMO_FULLSCREEN", IS_PI)
BG_COLOR = (178, 226, 204)        # BMO mint
INK = (0, 0, 0)
MOUTH_DARK = (32, 96, 64)
MOUTH_LIGHT = (96, 176, 120)
CLOSE_BUTTON_SIZE = 56
CLOSE_CONFIRM_S = 3.0
LOADING_FRAME_S = 0.4
BLINK_MIN_S, BLINK_MAX_S = 3.0, 6.0
BLINK_DURATION_S = 0.15
MIN_LOADING_S = 2.0

# --------------------------------------------------------------------------
# Metrics / helplines
# --------------------------------------------------------------------------
METRICS_EVERY_S = 30.0
HELPLINES = (
    ("Talian HEAL", "15555", "8am to midnight"),
    ("Befrienders KL", "03-7627 2929", "24 hours"),
)
