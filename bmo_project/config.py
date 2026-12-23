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


def _resolve_google_key() -> None:
    """Let .env name the Google key file relative to this folder, so it is found
    whichever folder BMO is started from."""
    key = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if key and not Path(key).is_absolute():
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(BASE_DIR / key)


_resolve_google_key()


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
GAME_DIR = ASSETS_DIR / "game"
# The BMO app's own icon (desktop launcher + window). The source picture has
# wide margins; tools/make_app_icon.py trims it into a 256x256 square.
APP_ICON_SOURCE = ASSETS_DIR / "BMO app icon.png"
APP_ICON = ASSETS_DIR / "bmo_icon.png"
# Game art (Jia Yi's files in assets/game/). Any missing file falls back to the
# shapes drawn in display.py, so the games never break over a lost PNG.
GAME_ART = {
    "background": "Jumping game background.png",  # BMO Jump scene (scrolls slowly)
    "bmo_stand": "bmo standing.png",               # runner on the ground
    "bmo_jump": "bmo jumping.png",                 # runner in the air
    "icon": "game icon.png",                       # idle-screen button that opens the games
    "rock": "rock.png",
    "paper": "paper.png",
    "scissors": "scissor.png",
}
# BMO Jump obstacles, by kind (games.OBSTACLE_SIZES). Each new obstacle picks
# one picture of its kind at random; add more files to a list for variety.
OBSTACLE_ART = {
    "small": ["1 block height ground obstacle.png", "1 block height obstacle 2.png",
              "1 block hight ground obstable 2.png", "ground 1 block high obstacle 3.png",
              "ground 1 block high obstacle 4.png"],
    "medium": ["2 block high ground obstacle.png", "2 block high obstacle 2.png"],
    "tall": ["3 block high ground obstacle.png"],
    "flying": ["1 duck obstacle.png", "floating duck obstacle 2.png"],
}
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
# Pins as the caps are actually wired in the case (found by pressing each cap
# on the Pi, 2026-12-21). They differ from BMO_Wiring_Simple.xlsx's labels:
# the function follows the cap, so e.g. "B1 Talk" (the red cap) is GPIO25.
BUTTON_PINS = {
    "B1": 25,  # red big      -> talk
    "B2": 22,  # d-pad right  -> show emotion
    "B3": 24,  # blue big     -> wellness tip
    "B4": 27,  # d-pad left   -> face on/off
    "B5": 17,  # d-pad up     -> volume +
    "B6": 23,  # d-pad down   -> volume -
    "B7": 26,  # green big    -> mute
}
PET_PIN = 4                 # TTP223, push-pull, HIGH while touched
BUTTON_ACTIVE_HIGH = _env_bool("BMO_BUTTON_ACTIVE_HIGH", True)  # not yet confirmed with a meter
BUTTON_BOUNCE_S = 0.05
VOLUME_REPEAT_DELAY_S = 0.5   # hold B5/B6 this long to start auto-repeat
# Hold red (B1) + green (B7) together this long to close BMO without the
# touch screen. Long enough that it can't happen by accident.
EXIT_COMBO = ("B1", "B7")
EXIT_COMBO_HOLD_S = 3.0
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
# 0.8 on the Pi (was 0.4): measured 2026-12-21, with the low-cut filter the
# quiet-room floor is only ~25 RMS at this gain, so quieter voices now count
MIC_GAIN = _env_float("BMO_MIC_GAIN", 0.8 if IS_PI else 1.0)
# The INMP441 starts with a large DC drift that takes ~1.5 s to settle each time
# capture opens (26 000 RMS falling to ~100). An 80 Hz low-cut removes it in
# < 0.1 s and leaves the voice untouched; the first 0.1 s is also dropped.
MIC_LOWCUT_HZ = _env_float("BMO_MIC_LOWCUT_HZ", 80.0 if IS_PI else 0.0)  # 0 = off
MIC_SETTLE_S = 0.1 if IS_PI else 0.0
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
# int16 RMS floor treated as speech. Pi: 80 (~4x the filtered quiet-room floor
# of ~20). 300 missed normal speech at 40-80 cm on 2026-12-21, so detection
# now leans on the measured noise floor (SPEECH_NOISE_FACTOR) instead.
SPEECH_RMS_MIN = _env_float("BMO_SPEECH_RMS_MIN", 80.0 if IS_PI else 500.0)
# Quiet recordings are boosted (up to this many times) before speech-to-text
STT_MAX_BOOST = 8.0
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
FER_MIRROR_AVERAGE = True         # average face + mirrored face (+1.3 % on FER2013)
# 1 = keep the last 30 face crops in logs/faces/ (on the device only) to see
# why a reading is wrong. Off by default for privacy.
SAVE_FACE_CROPS = _env_bool("BMO_SAVE_FACE_CROPS", False)
# FER2013 index order -> app labels (check against the model in use!)
FER_LABELS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
NEGATIVE_EMOTIONS = ("sad", "angry")   # HTA: proactive check-in only for these

# --------------------------------------------------------------------------
# Conversation / wellness timings
# --------------------------------------------------------------------------
# A sad/angry stretch only ends after this long of NOT looking sad/angry, so a
# split-second misread (angry -> happy -> angry) keeps the 20 s timer running.
NEGATIVE_GRACE_S = 3.0
CHECKIN_AFTER_S = _env_float("BMO_CHECKIN_AFTER_S", 20.0)  # sad/angry must last this long (HTA had 30 s)
CORRECTION_COOLDOWN_S = 10 * 60   # "I'm just tired"
NOT_NOW_COOLDOWN_S = 15 * 60      # "Not now"
AFTER_CHECKIN_COOLDOWN_S = 15 * 60  # don't nag right after a completed check-in
FOLLOWUP_WINDOW_S = 8.0
WAKE_RESPONSE_S = 2.0
CONVERSATION_TURNS_KEPT = 4       # user+assistant pairs sent to Claude (keeps each call small)
BREAK_SECONDS = 60
BREATHING_PATTERN = (("Breathe in", 4.0), ("Hold", 2.0), ("Breathe out", 6.0))
BREATHING_CYCLES = 3
PET_COOLDOWN_S = 4.0
PET_FACE_S = 2.0
EVENT_MAX_AGE_S = 6.0             # presses older than this (BMO was busy) are dropped

# --------------------------------------------------------------------------
# Games (games.py). While a game runs the buttons become game controls:
# red B1 / blue B3 / D-pad = play, green B7 = quit the game.
# --------------------------------------------------------------------------
GAME_READY_TIMEOUT_S = 20.0       # BMO Jump: nobody pressed jump -> leave the game
GAME_CHOICE_TIMEOUT_S = 10.0      # "play again?" wait on the game-over screen
GAME_MENU_TIMEOUT_S = 10.0        # on-screen game picker closes by itself
GAME_SOUND_MAX_AGE_S = 0.3        # drop sound effects that would play late
RPS_FIRST_TO = 2                  # best of three
RPS_MAX_ROUNDS = 7                # cap so a run of draws can't go on forever
RPS_MOVE_TIMEOUT_S = 8.0          # time to pick rock/paper/scissors each round
RPS_MAX_MISSES = 2                # rounds with no pick before BMO ends the game

# --------------------------------------------------------------------------
# Cloud
# --------------------------------------------------------------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY") or ""
CLAUDE_MODEL = os.getenv("BMO_CLAUDE_MODEL", "claude-haiku-5-5")
CLAUDE_MAX_TOKENS = 150           # caps reply length (and cost); 1-3 spoken sentences fit easily
CLAUDE_TIMEOUT_S = 8.0
# Credit safety (llm_guard.py). A runaway loop stops at these caps; BMO then
# says so and the buttons / games keep working. Also set a spend limit in the
# Claude Console - that is the real ceiling.
MOCK_LLM = _env_bool("BMO_MOCK_LLM", False)            # 1 = canned replies, no API calls
LLM_DAILY_CAP = int(os.getenv("BMO_LLM_DAILY_CAP", "200"))   # Claude calls per day
LLM_HOURLY_CAP = int(os.getenv("BMO_LLM_HOURLY_CAP", "60"))  # ... and per rolling hour
MAX_FOLLOWUP_REPLIES = 8          # replies in one conversation before BMO pauses it
LLM_BUDGET_FILE = DATA_DIR / "llm_budget.json"
# Weather for "what's the weather tomorrow?" (live_info.py, Open-Meteo: free,
# no key). Defaults to Bandar Sunway; set your own place in .env.
WEATHER_COUNTRY = os.getenv("BMO_WEATHER_COUNTRY", "MY")  # preferred when a place name is ambiguous
WEATHER_CACHE_S = 15 * 60         # reuse a fetched forecast for this long
WEATHER_PLACE = os.getenv("BMO_WEATHER_PLACE", "Bandar Sunway")
WEATHER_LAT = _env_float("BMO_WEATHER_LAT", 3.0670)
WEATHER_LON = _env_float("BMO_WEATHER_LON", 101.6040)           # today's call count (survives restarts)
# US$ per million tokens (input, output) for the usage log. Check current
# prices at claude.com/pricing before quoting them in the report.
LLM_PRICES_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
# free = SpeechRecognition's free Google recognizer (testing); cloud = Google Cloud
# Speech-to-Text (needs a key); auto = cloud when its key is set, else free.
STT_ENGINE = os.getenv("BMO_STT_ENGINE", "auto").strip().lower()
STT_LANGUAGE = os.getenv("BMO_STT_LANGUAGE", "en-US")
STT_ALT_LANGUAGES = [s for s in os.getenv("BMO_STT_ALT_LANGUAGES", "en-MY,ms-MY").split(",") if s]
# Words BMO expects to hear; passed to Google STT as hints so short replies
# ("paper", "yes", "bye BMO") are recognised more reliably.
STT_HINTS = ["BMO", "hey BMO", "bye BMO", "rock", "paper", "scissors", "yes", "no",
             "not now", "play again", "let's play a game", "BMO Jump",
             "how do I look", "breathing", "break", "weather"]
# 1 = keep the last few recordings in logs/heard/*.wav (stays on the device) so
# mic problems can be listened to and measured. Off by default for privacy.
SAVE_HEARD_AUDIO = _env_bool("BMO_SAVE_HEARD_AUDIO", False)
SAVE_HEARD_KEEP = 10

# Subtitles stay up while BMO speaks, then this long after it finishes
CAPTION_LINGER_S = 2.0
STT_TIMEOUT_S = 6.0
TTS_LANG = "en"
TTS_TLD = os.getenv("BMO_TTS_TLD", "com")

# BMO's voice (tts.py). piper = offline on the Pi (default); edge = edge-tts
# child voice (online, unofficial); gtts = old Google Translate voice.
TTS_ENGINE = os.getenv("BMO_TTS_ENGINE", "piper")
PIPER_DIR = MODELS_DIR / "piper"
PIPER_VOICE = os.getenv("BMO_PIPER_VOICE", "en_US-hfc_female-medium")  # name in models/piper/ or a path
VOICE_PITCH = float(os.getenv("BMO_VOICE_PITCH", "5"))     # semitones up (small, childlike)
VOICE_SPEED = float(os.getenv("BMO_VOICE_SPEED", "1.1"))   # 1.0 = normal speaking rate
VOICE_ROBOT = float(os.getenv("BMO_VOICE_ROBOT", "0.3"))   # 0 = off ... 1 = very robotic
VOICE_RING_HZ = float(os.getenv("BMO_VOICE_RING_HZ", "55"))  # metallic shimmer frequency
EDGE_VOICE = os.getenv("BMO_EDGE_VOICE", "en-US-AnaNeural")
EDGE_RATE = os.getenv("BMO_EDGE_RATE", "+10%")
EDGE_PITCH = os.getenv("BMO_EDGE_PITCH", "+15Hz")
EDGE_TIMEOUT_S = 6.0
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
LOADING_FRAME_S = 0.4
BLINK_MIN_S, BLINK_MAX_S = 3.0, 6.0
BLINK_DURATION_S = 0.15
MIN_LOADING_S = 2.0
# Optional clip played right after the loading screen, before the greeting.
# Drop your own file in as assets/sounds/startup.wav (or .mp3 / .ogg); it is
# gitignored so copyrighted audio never ends up in the repo. BMO_STARTUP_SOUND
# can point to another file, or be set to "off" to disable it.
STARTUP_SOUND = os.getenv("BMO_STARTUP_SOUND", "")

# --------------------------------------------------------------------------
# Metrics / helplines
# --------------------------------------------------------------------------
METRICS_EVERY_S = 30.0
HELPLINES = (
    ("Talian HEAL", "15555", "8am to midnight"),
    ("Befrienders KL", "03-7627 2929", "24 hours"),
)
