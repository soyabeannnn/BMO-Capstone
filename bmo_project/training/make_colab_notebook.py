"""Build training/train_fer_colab.ipynb from the scripts in this folder.

    python training/make_colab_notebook.py

Why a generator: the notebook embeds fer_data.py, fetch_fer2013.py and
train_fer.py verbatim (via %%writefile), so Colab trains with exactly the code
in the repo. Re-run this after changing any of those scripts.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMBED = ["fer_data.py", "fetch_fer2013.py", "train_fer.py"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(True)}


QUICK_EVAL = r'''
# Quick sanity check on the FER2013 PrivateTest split (3,589 images) with the
# exported .tflite. The number for the report comes from training/eval_fer.py on
# the laptop, which uses BMO's own preprocessing code.
import json, sys
import numpy as np, tensorflow as tf
sys.path.insert(0, "training")
from fer_data import load_split

meta = json.load(open("models/emotion_model.json"))
interp = tf.lite.Interpreter(model_path="models/emotion_model.tflite")
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
size = meta["input_size"]
x, y = load_split("data/fer2013.csv", "test")
correct = 0
for img, label in zip(x, y):
    t = tf.image.resize(img[None, ..., None].astype(np.float32), (size, size))
    t = tf.image.grayscale_to_rgb(t).numpy() / 127.5 - 1.0
    interp.set_tensor(inp["index"], t.astype(inp["dtype"]))
    interp.invoke()
    correct += int(np.argmax(interp.get_tensor(out["index"])[0]) == label)
print(f"PrivateTest accuracy: {100 * correct / len(y):.2f}% on {len(y)} images")
'''


def main():
    cells = [
        md("""
# BMO: train the emotion model (MobileNet-V2 on FER2013)

1. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
2. Training takes about 20–40 minutes on a T4.
3. The last cell downloads `emotion_model.tflite` and `emotion_model.json`.
   Put both in `bmo_project/models/` on the laptop (and later on the Pi).

The scripts below are copied from `bmo_project/training/` by
`make_colab_notebook.py`. Edit the repo scripts, not this notebook.
"""),
        code("""
!nvidia-smi -L || echo "No GPU: Runtime > Change runtime type > T4 GPU"
import tensorflow as tf
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
!mkdir -p training models data
"""),
    ]
    for name in EMBED:
        src = (HERE / name).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile training/{name}\n{src}"))
    cells += [
        md("## 1. Download FER2013 (public Hugging Face mirror, original splits)"),
        code("!python training/fetch_fer2013.py --out data/fer2013.csv"),
        md("## 2. Train (head only, then fine-tune) and export to TFLite (float16)"),
        code("!python training/train_fer.py --data data/fer2013.csv"),
        md("## 3. Quick test-split check"),
        code(QUICK_EVAL),
        md("## 4. Download the model files → put them in `bmo_project/models/`"),
        code("""
from google.colab import files
files.download("models/emotion_model.tflite")
files.download("models/emotion_model.json")
"""),
    ]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    out = HERE / "train_fer_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
