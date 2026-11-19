"""FER2013 loading for training and evaluation.

Supports both common distributions:
- the original ``fer2013.csv`` (columns emotion, pixels, Usage). Splits:
  Training (28,709), PublicTest (3,589, used for validation), PrivateTest
  (3,589, the held-out TEST split reported in the dissertation).
- the Kaggle image-folder version: <root>/train/<class>/*.png and
  <root>/test/<class>/*.png (its test folder has 7,178 images = both test
  splits combined - say which one you used in the report).
Returns uint8 arrays (N, 48, 48) and int labels in FER2013 order.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Tuple

import numpy as np

FER_ORDER = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
APP_LABELS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]


def load_csv(path: Path, usage: str) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["Usage"] != usage:
                continue
            xs.append(np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48))
            ys.append(int(row["emotion"]))
    return np.stack(xs), np.array(ys, dtype=np.int64)


def load_folder(root: Path) -> Tuple[np.ndarray, np.ndarray]:
    import cv2
    xs, ys = [], []
    for idx, name in enumerate(FER_ORDER):
        for p in sorted((root / name).glob("*")):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (48, 48):
                img = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
            xs.append(img)
            ys.append(idx)
    if not xs:
        raise FileNotFoundError(f"no images under {root}/<{'|'.join(FER_ORDER)}>/")
    return np.stack(xs), np.array(ys, dtype=np.int64)


def load_split(data: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """split: 'train' | 'val' | 'test'."""
    data = Path(data)
    if data.suffix == ".csv":
        usage = {"train": "Training", "val": "PublicTest", "test": "PrivateTest"}[split]
        return load_csv(data, usage)
    if split == "val":
        raise ValueError("folder datasets have no val split; train_fer.py holds out 10%")
    return load_folder(data / split)
