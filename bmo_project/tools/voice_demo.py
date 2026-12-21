"""Render the same lines with different voices/effect settings to compare them.

    python tools/voice_demo.py                     # every Piper voice in models/piper/ + edge Ana
    python tools/voice_demo.py --play              # also play each one (laptop speakers)
    python tools/voice_demo.py --voice en_US-amy-medium --pitch 4 5 6 --robot 0 0.3 0.6

WAVs go to logs/voice_demo/. Put the settings you like in .env
(BMO_PIPER_VOICE, BMO_VOICE_PITCH, BMO_VOICE_SPEED, BMO_VOICE_ROBOT), then
re-run tools/prerender_phrases.py so the cached fixed lines use the new voice.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from hw.audio_io import save_wav  # noqa: E402
from tts import TextToSpeech  # noqa: E402

LINE = "Hi! I'm BMO! Do you want to play a game with BMO? Yay, that sounds super fun!"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=LINE)
    ap.add_argument("--voice", nargs="*", help="Piper voice names (default: all in models/piper)")
    ap.add_argument("--pitch", nargs="*", type=float, default=[config.VOICE_PITCH])
    ap.add_argument("--speed", type=float, default=config.VOICE_SPEED)
    ap.add_argument("--robot", nargs="*", type=float, default=[config.VOICE_ROBOT])
    ap.add_argument("--no-edge", action="store_true", help="skip the online edge-tts Ana sample")
    ap.add_argument("--play", action="store_true")
    args = ap.parse_args()

    voices = args.voice or sorted(p.stem for p in config.PIPER_DIR.glob("*.onnx"))
    out_dir = config.LOG_DIR / "voice_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [("piper", v, p, r) for v in voices for p in args.pitch for r in args.robot]
    if not args.no_edge:
        jobs += [("edge", config.EDGE_VOICE, 0.0, r) for r in args.robot]

    for engine, voice, pitch, robot in jobs:
        tts = TextToSpeech(engine=engine, piper_voice=voice, pitch_st=pitch,
                           speed=args.speed, robot=robot)
        t0 = time.perf_counter()
        try:
            mono, rate = tts._render(args.text)  # bypass the cache on purpose
        except Exception as exc:
            print(f"{engine:5} {voice:28} FAILED: {exc}")
            continue
        dt = time.perf_counter() - t0
        name = f"{engine}_{voice}_p{pitch:g}_r{robot:g}.wav"
        save_wav(out_dir / name, mono, rate)
        print(f"{name:55} {len(mono) / rate:4.1f}s audio, rendered in {dt:.2f}s")
        if args.play:
            import sounddevice as sd
            sd.play(mono, rate)
            sd.wait()
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
