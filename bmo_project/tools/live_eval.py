"""Live FER evaluation (target >= 70 %): 10 people x 7 emotions x 10 s.

    python tools/live_eval.py --participant P01

Prompts each emotion in turn and logs every prediction (raw + smoothed)
against the prompted label to logs/live_eval.csv, then prints accuracy.
Uses the same camera + detector code as the app.
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from emotion_detector import EmotionDetector  # noqa: E402
from hw.camera import make_camera  # noqa: E402
from metrics import CsvLogger  # noqa: E402
from state_manager import StateManager  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--settle", type=float, default=2.0,
                    help="seconds ignored at the start of each emotion")
    args = ap.parse_args()

    csv = CsvLogger(config.LOG_DIR / "live_eval.csv",
                    ["participant", "prompted", "raw", "smoothed"])
    current = {"label": None, "record": False}
    hits = defaultdict(lambda: [0, 0])

    def on_pred(raw, smoothed):
        if current["record"] and raw is not None:
            csv.log(participant=args.participant, prompted=current["label"],
                    raw=raw, smoothed=smoothed)
            hits[current["label"]][0] += int(smoothed == current["label"])
            hits[current["label"]][1] += 1

    state = StateManager()
    det = EmotionDetector(state, make_camera, on_prediction=on_pred)
    det.start()
    det.ready.wait(15)
    try:
        for label in config.FER_LABELS:
            input(f"\nNext: look {label.upper()} at the camera. Press Enter to start...")
            current.update(label=label, record=False)
            time.sleep(args.settle)
            current["record"] = True
            time.sleep(args.seconds)
            current["record"] = False
            c, n = hits[label]
            print(f"  {label}: {c}/{n} = {100 * c / max(n, 1):.0f}%")
    finally:
        state.stop_event.set()
        det.join(5)
    total_c = sum(c for c, _ in hits.values())
    total_n = sum(n for _, n in hits.values())
    print(f"\nOverall live accuracy: {100 * total_c / max(total_n, 1):.1f}% "
          f"({total_n} predictions, FPS {det.fps:.1f})")


if __name__ == "__main__":
    main()
