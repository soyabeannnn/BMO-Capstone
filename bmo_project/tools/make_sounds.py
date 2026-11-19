"""Generate BMO's chime and giggle as mono WAVs (playback duplicates to stereo).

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


if __name__ == "__main__":
    config.SOUNDS_DIR.mkdir(parents=True, exist_ok=True)
    save_wav(config.SOUNDS_DIR / "chime.wav", chime().astype(np.float32), RATE)
    save_wav(config.SOUNDS_DIR / "giggle.wav", giggle().astype(np.float32), RATE)
    print("wrote", config.SOUNDS_DIR)
