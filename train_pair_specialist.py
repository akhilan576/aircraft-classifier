"""3-way specialist for the confusable trio F-16 / F-22 / F-35 at higher resolution.

The 5-class generalist loses most of its errors inside this trio (34 F-22<->F-35
cross-errors + 24 F-16->F-35 in the v8+v11 ensemble). A specialist at 320px can
use finer shape detail and its probabilities are fused with the generalist later.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

from config import LABELS
from split_data import group_splits

TRIO = ["F16", "F22", "F35"]
TRIO_KEYS = list(LABELS)
TRIO_INDEX = [TRIO_KEYS.index(k) for k in TRIO]
NAMES = [LABELS[k] for k in TRIO]


def build(size):
    backbone = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", pooling="avg")
    backbone.trainable = False
    L = tf.keras.layers
    inputs = L.Input((size, size, 3))
    x = L.RandomFlip("horizontal")(inputs)
    x = L.RandomRotation(0.08, fill_mode="reflect")(x)
    x = L.RandomZoom(0.18, fill_mode="reflect")(x)
    x = L.RandomTranslation(0.08, 0.08, fill_mode="reflect")(x)
    x = L.RandomContrast(0.15)(x)
    x = backbone(x)
    x = L.Dropout(0.3)(x)
    x = L.Dense(256, activation="relu")(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(len(TRIO), activation="softmax")(x)
    return tf.keras.Model(inputs, out), backbone


def dataset(rows, training, size, weights):
    ds = tf.data.Dataset.from_tensor_slices(
        ([p for p, _ in rows], [l for _, l in rows], [weights[l] for _, l in rows]))
    if training:
        ds = ds.shuffle(len(rows), seed=42, reshuffle_each_iteration=True)

    def read(path, label, w):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        return tf.image.resize(img, (size, size), antialias=True), tf.one_hot(label, len(TRIO)), w

    return ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crop", type=Path)
    ap.add_argument("--output", type=Path, default=Path(__file__).parent / "five-specialist-models")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--head-epochs", type=int, default=6)
    ap.add_argument("--ft-epochs", type=int, default=14)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(555)
    train, val, test = group_splits(args.crop)
    remap = {old: new for new, old in enumerate(TRIO_INDEX)}

    def pick(rows):
        return [(p, remap[l]) for p, l in rows if l in remap]

    tr, va = pick(train), pick(val)
    counts = Counter(l for _, l in tr)
    mean = sum(counts.values()) / len(TRIO)
    weights = [(mean / counts[i]) ** 0.5 if counts[i] else 0 for i in range(len(TRIO))]
    print(f"specialist trio train={len(tr)} val={len(va)} size={args.size} weights={[round(w,3) for w in weights]}", flush=True)

    tr_ds = dataset(tr, True, args.size, weights)
    va_ds = dataset(va, False, args.size, weights)
    args.output.mkdir(parents=True, exist_ok=True)
    model, backbone = build(args.size)
    model.compile(optimizer=tf.keras.optimizers.Adam(4e-4),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  metrics=["accuracy"])
    h1 = model.fit(tr_ds, validation_data=va_ds, epochs=args.head_epochs, verbose=2)
    print(f"head best val={max(h1.history['val_accuracy']):.4f}", flush=True)

    backbone.trainable = True
    for i, layer in enumerate(backbone.layers):
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization) and i >= len(backbone.layers) - 50
    model.compile(optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-5, args.ft_epochs * (len(tr) // 32))),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  metrics=["accuracy"])
    history = model.fit(tr_ds, validation_data=va_ds, epochs=args.ft_epochs, verbose=2,
                        callbacks=[
                            tf.keras.callbacks.ModelCheckpoint(args.output / "best_accuracy.keras",
                                                               monitor="val_accuracy", mode="max", save_best_only=True),
                            tf.keras.callbacks.CSVLogger(str(args.output / "history.csv")),
                            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=6,
                                                             restore_best_weights=True)])
    best = tf.keras.models.load_model(args.output / "best_accuracy.keras", compile=False)
    best.save(args.output / "specialist.keras")
    metrics = best.evaluate(va_ds, return_dict=True)
    print(f"specialist final val: {metrics}", flush=True)
    (args.output / "training.json").write_text(json.dumps({
        "classes": NAMES, "image_size": args.size,
        "head_best_val": max(h1.history["val_accuracy"]),
        "ft_epochs": len(history.history["loss"]),
        "validation_metrics": {k: float(v) for k, v in metrics.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
