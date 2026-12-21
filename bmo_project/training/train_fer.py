"""Train MobileNet-V2 on FER2013 and export a TFLite model for the Pi.

Run on a laptop/Colab with full TensorFlow (NOT on the Pi):
    pip install tensorflow opencv-python numpy
    python training/train_fer.py --data fer2013.csv            # or a folder dataset
    python training/train_fer.py --data fer2013.csv --quant int8

Outputs (copy both to the Pi's models/ folder):
    models/emotion_model.tflite
    models/emotion_model.json   labels + normalisation, read by emotion_detector.py

Method (for the report): 48x48 grayscale faces are upscaled to 96x96 and
replicated to 3 channels so ImageNet-pretrained MobileNet-V2 weights can be
reused. Stage 1 trains only the new head (backbone frozen); stage 2 fine-tunes
the whole network with a lower learning rate. Augmentation (flip, small
rotation/zoom/shift, contrast), label smoothing and class weights (FER2013's
'disgust' class is tiny) help generalisation. Inputs are scaled to [-1, 1]
(MobileNet-V2's convention).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fer_data import APP_LABELS, load_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="fer2013.csv or folder with train/ test/")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--head-epochs", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=1.0, help="MobileNet-V2 width multiplier")
    ap.add_argument("--quant", choices=["float16", "int8"], default="float16")
    ap.add_argument("--out", default=str(ROOT / "models" / "emotion_model.tflite"))
    ap.add_argument("--limit", type=int, default=0,
                    help="use only the first N train/val images (quick pipeline smoke test)")
    args = ap.parse_args()

    import tensorflow as tf

    x_train, y_train = load_split(args.data, "train")
    if str(args.data).endswith(".csv"):
        x_val, y_val = load_split(args.data, "val")
    else:
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(x_train))
        n_val = len(idx) // 10
        x_val, y_val = x_train[idx[:n_val]], y_train[idx[:n_val]]
        x_train, y_train = x_train[idx[n_val:]], y_train[idx[n_val:]]
    if args.limit:
        x_train, y_train = x_train[:args.limit], y_train[:args.limit]
        x_val, y_val = x_val[:args.limit], y_val[:args.limit]
    print(f"train {len(x_train)}  val {len(x_val)}")

    size = args.size

    def to_rgb(x, y):
        """48x48 uint8 -> size x size x 3 float in [0, 255] (NOT yet normalised)."""
        x = tf.cast(x[..., None], tf.float32)
        x = tf.image.resize(x, (size, size))
        return tf.image.grayscale_to_rgb(x), tf.one_hot(y, 7)

    def normalise(x, y):
        return x / 127.5 - 1.0, y  # MobileNet-V2 convention, matches emotion_model.json

    def prep(x, y):
        return normalise(*to_rgb(x, y))

    # Augment while pixels are still in [0, 255]. Keras 3's RandomContrast clips
    # its output to value_range=(0, 255); applied after normalising to [-1, 1] it
    # turned every darker-than-mid-grey pixel black, so the model trained on
    # washed-out faces and scored ~45% (biased towards 'sad') on clean test images.
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.06),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomTranslation(0.06, 0.06),
        tf.keras.layers.RandomContrast(0.2),
    ])

    train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                .shuffle(10_000).map(to_rgb, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(args.batch)
                .map(lambda x, y: (tf.clip_by_value(augment(x, training=True), 0.0, 255.0), y),
                     num_parallel_calls=tf.data.AUTOTUNE)
                .map(normalise, num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((x_val, y_val))
              .map(prep).batch(args.batch).prefetch(tf.data.AUTOTUNE))

    # Guard against this class of bug: one augmented batch must still span [-1, 1].
    sample, _ = next(iter(train_ds))
    lo, hi = float(tf.reduce_min(sample)), float(tf.reduce_max(sample))
    print(f"augmented batch range [{lo:.2f}, {hi:.2f}] (expect about [-1, 1])")
    if lo > -0.5:
        raise SystemExit("augmentation is clipping dark pixels - check the augment pipeline")

    counts = np.bincount(y_train, minlength=7)
    class_weight = {i: float(len(y_train) / (7 * max(c, 1))) for i, c in enumerate(counts)}

    base = tf.keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                             weights="imagenet", alpha=args.alpha)
    inputs = tf.keras.Input((size, size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(7, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

    # Stage 1: head only
    base.trainable = False
    model.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, class_weight=class_weight)

    # Stage 2: fine-tune everything
    base.trainable = True
    steps = args.epochs * int(np.ceil(len(x_train) / args.batch))
    lr = tf.keras.optimizers.schedules.CosineDecay(1e-4, steps)
    model.compile(tf.keras.optimizers.Adam(lr), loss, metrics=["accuracy"])
    ckpt = ROOT / "training" / "best.keras"
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weight,
              callbacks=[tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy",
                                                            save_best_only=True),
                         tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                                          restore_best_weights=True)])

    # Export
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if args.quant == "float16":
        conv.target_spec.supported_types = [tf.float16]
    else:
        def rep():
            for i in range(0, min(500, len(x_train))):
                x, _ = prep(x_train[i:i + 1], y_train[i:i + 1])
                yield [x]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(conv.convert())
    meta = {"labels": APP_LABELS, "normalisation": "-1_1", "input_size": size,
            "source_size": 48, "quantisation": args.quant, "backbone": f"MobileNetV2 a={args.alpha}"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) + {out.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
