"""Validate the audio channel fix on the Pi (CLAUDE.md build step 4).

    python tools/audio_check.py            # list devices, record 4 s, play it back
    python tools/audio_check.py --tone     # play a 1 kHz tone on BOTH channels

What to expect: the recording level printout should be well below clipping
(adjust BMO_MIC_GAIN), and the playback should be audible on the single
speaker (which only hears the RIGHT channel - proving the mono->stereo dup).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from hw.audio_io import AudioIO, rms_int16  # noqa: E402
from state_manager import StateManager  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tone", action="store_true")
    ap.add_argument("--seconds", type=float, default=4.0)
    args = ap.parse_args()

    import sounddevice as sd
    print(sd.query_devices())
    state = StateManager()
    audio = AudioIO(state)
    print(f"using input={audio.in_device} output={audio.out_device} gain={config.MIC_GAIN}")

    if args.tone:
        t = np.arange(int(48_000 * 1.5)) / 48_000
        audio.play(0.5 * np.sin(2 * np.pi * 1000 * t).astype(np.float32), 48_000)
        return

    print(f"Recording {args.seconds:.0f} s - say something...")
    chunks = []
    end = time.time() + args.seconds
    while time.time() < end:
        chunks.append(audio.read16k(1600))
    rec = np.concatenate(chunks)
    peak = int(np.abs(rec.astype(np.int32)).max())
    print(f"RMS={rms_int16(rec):.0f}  peak={peak} (int16 max 32767)")
    if peak >= 32000:
        print("Clipping! Lower BMO_MIC_GAIN.")
    print("Playing back on both channels...")
    audio.play(rec, config.STT_SAMPLE_RATE)
    audio.close()


if __name__ == "__main__":
    main()
