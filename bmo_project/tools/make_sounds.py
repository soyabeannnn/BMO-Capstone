"""Generate BMO's chime, giggle and game sounds as mono WAVs (playback
duplicates to stereo).

Run once: python tools/make_sounds.py   (files are committed in assets/sounds/)
Replace them with recorded sounds any time - keep them mono.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from hw.audio_io import save_wav  # noqa: E402

RATE = 24_000


def tone(freq, dur, vol=0.5, decay=6.0):
    t = np.arange(int(RATE * dur)) / RATE
    env = np.exp(-decay * t) * np.minimum(1.0, t / 0.005)
    return vol * env * np.sin(2 * np.pi * freq * t)


def chime():
    # two rising notes: "ready to listen"
    return np.concatenate([tone(880, 0.12, decay=10), tone(1320, 0.25, decay=8)])


def giggle():
    parts = []
    for i, f in enumerate([700, 820, 760, 900, 840]):
        t = np.arange(int(RATE * 0.07)) / RATE
        vib = np.sin(2 * np.pi * (f + 60 * np.sin(2 * np.pi * 30 * t)) * t)
        env = np.sin(np.pi * t / t[-1])
        parts.append(0.4 * env * vib)
        parts.append(np.zeros(int(RATE * 0.03)))
    return np.concatenate(parts)


def sweep(f0, f1, dur, vol=0.4):
    """Pitch glide f0 -> f1 Hz (short square-ish blip, retro game style)."""
    t = np.arange(int(RATE * dur)) / RATE
    freq = f0 + (f1 - f0) * t / dur
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    env = np.minimum(1.0, t / 0.004) * np.minimum(1.0, (dur - t) / 0.02)
    return vol * env * np.tanh(3 * np.sin(phase))


# Game sound effects (games.py / voice_response.py). Kept very short so they
# never lag behind the action on screen.
def jump():
    return sweep(420, 900, 0.10, vol=0.3)


def point():
    return np.concatenate([tone(1047, 0.07, decay=12), tone(1568, 0.16, decay=10)])


def bump():
    return np.concatenate([sweep(500, 140, 0.28, vol=0.4), np.zeros(int(RATE * 0.02))])


def win():
    return np.concatenate([tone(f, 0.09, decay=9) for f in (784, 988, 1175)] +
                          [tone(1568, 0.25, decay=6)])


def lose():
    return np.concatenate([tone(f, 0.14, decay=7) for f in (660, 588, 494)])


SOUNDS = {"chime": chime, "giggle": giggle, "jump": jump, "point": point,
          "bump": bump, "win": win, "lose": lose}


if __name__ == "__main__":
    config.SOUNDS_DIR.mkdir(parents=True, exist_ok=True)
    for name, make in SOUNDS.items():
        save_wav(config.SOUNDS_DIR / f"{name}.wav", make().astype(np.float32), RATE)
    print("wrote", config.SOUNDS_DIR)
