"""Offline FER accuracy on the FER2013 test split (target >= 80 %).

    python training/eval_fer.py --data fer2013.csv     # PrivateTest = 3,589 images

Uses the SAME preprocessing code as the running app (EmotionClassifier), so
the number reflects what BMO actually does. Writes logs/fer_eval.json with
overall accuracy, per-class accuracy and the confusion matrix.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
import config  # noqa: E402
from emotion_detector import EmotionClassifier  # noqa: E402
from fer_data import APP_LABELS, load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=str(config.EMOTION_MODEL_PATH))
    args = ap.parse_args()

    import cv2
    x, y = load_split(args.data, "test")
    clf = EmotionClassifier(Path(args.model), Path(args.model).with_suffix(".json"))
    label_idx = {name: i for i, name in enumerate(APP_LABELS)}
    conf = np.zeros((7, 7), dtype=int)
    t0 = time.perf_counter()
    for img, true in zip(x, y):
        pred, _ = clf.predict(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        conf[true, label_idx[pred]] += 1
    dt = time.perf_counter() - t0
    acc = np.trace(conf) / conf.sum()
    per_class = {APP_LABELS[i]: round(float(conf[i, i] / max(conf[i].sum(), 1)), 4) for i in range(7)}
    report = {"model": str(args.model), "n_images": int(conf.sum()), "accuracy": round(float(acc), 4),
              "per_class": per_class, "confusion_matrix(rows=true, cols=pred)": conf.tolist(),
              "labels": APP_LABELS, "ms_per_image": round(1000 * dt / len(x), 2)}
    out = config.LOG_DIR / "fer_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nAccuracy {100 * acc:.2f}% on {conf.sum()} images (target 80%)")


if __name__ == "__main__":
    main()
