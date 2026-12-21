"""Download FER2013 and rebuild the original ``fer2013.csv``.

    python training/fetch_fer2013.py                 # -> data/fer2013.csv
    python training/fetch_fer2013.py --out fer2013.csv

Why: Kaggle needs a login, but a public Hugging Face mirror
(Aaryan333/fer2013_train_publicTest_privateTest) keeps the three ORIGINAL
splits as parquet files with PNG images: Training 28,709, PublicTest 3,589,
PrivateTest 3,589. That is exactly the split layout of the original CSV, so
this script rewrites it as ``emotion,pixels,Usage``. Then fer_data.py,
train_fer.py and eval_fer.py work unchanged, and the test split we report
(PrivateTest) matches the one other FER2013 papers report.

Needs: pandas, pyarrow, numpy, opencv (or Pillow). About 135 MB to download.
"""
from __future__ import annotations

import argparse
import csv
import io
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ("https://huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest"
        "/resolve/main/data/")
SPLITS = {  # parquet file -> Usage value in the original CSV
    "train-00000-of-00001-5eab84e1c6a2fc27.parquet": "Training",
    "publicTest-00000-of-00001-f41bb7384b8aad6e.parquet": "PublicTest",
    "privateTest-00000-of-00001-4b8a0715cf1b7560.parquet": "PrivateTest",
}
EXPECTED = {"Training": 28709, "PublicTest": 3589, "PrivateTest": 3589}


def _decode_png(data: bytes) -> np.ndarray:
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    except ImportError:
        from PIL import Image
        img = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
    if img.shape != (48, 48):
        raise ValueError(f"unexpected image shape {img.shape}")
    return img


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "fer2013.csv"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.parent / "fer2013_parquet"
    cache.mkdir(exist_ok=True)

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["emotion", "pixels", "Usage"])
        for name, usage in SPLITS.items():
            local = cache / name
            if not local.exists():
                print(f"downloading {usage} ...")
                urllib.request.urlretrieve(BASE + name, local)
            df = pd.read_parquet(local)
            if len(df) != EXPECTED[usage]:
                raise SystemExit(f"{usage}: expected {EXPECTED[usage]} rows, got {len(df)}")
            for label, image in zip(df["label"], df["image"]):
                pixels = _decode_png(image["bytes"])
                w.writerow([int(label), " ".join(map(str, pixels.ravel())), usage])
            print(f"{usage}: {len(df)} images, class counts {np.bincount(df['label'], minlength=7).tolist()}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
