"""v14: 3-way F-16/F-22/F-35 specialist at 384px, initialised from the v13 generalist.

The generalist's remaining errors are concentrated inside this trio. A higher
resolution specialist can use canopy/tail/intake detail that is blurred at 320.
Its probabilities are fused back into the generalist's 5-class output at eval
time (see fusion_eval.py); the generalist's B-2/F-14 head is untouched.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

from config import LABELS
from split_data import group_splits
from train_five_v13 import copy_weights


TRIO_KEYS = ["F16", "F22", "F35"]
TRIO = [list(LABELS).index(k) for k in TRIO_KEYS]
NAMES = [LABELS[k] for k in TRIO_KEYS]


def build(size):
    backbone = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", pooling="avg")
    backbone.trainable = False
    L = tf.keras.layers
    inputs = L.Input((size, size, 3))
    x = L.RandomFlip("horizontal")(inputs)
    x = L.RandomRotation(0.08, fill_mode="reflect")(x)
    x = L.RandomZoom(0.15, fill_mode="reflect")(x)
    x = L.RandomTranslation(0.08, 0.08, fill_mode="reflect")(x)
    x = L.RandomContrast(0.15)(x)
    x = backbone(x)
    x = L.Dropout(0.3)(x)
    x = L.Dense(256, activation="relu")(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(len(TRIO), activation="softmax")(x)
    return tf.keras.Model(inputs, out), backbone


def dataset(rows, training, size, cache=True):
    paths = [p for p, _ in rows]
    labels = [l for _, l in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def read(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (size, size), antialias=True)
        return tf.cast(image, tf.uint8), label

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(len(rows), seed=42, reshuffle_each_iteration=True)
    ds = ds.batch(32)

    def prepare(images, labels_batch):
        images = tf.cast(images, tf.float32)
        if training:
            images = tf.image.random_brightness(images, 0.10 * 255)
        return images, tf.one_hot(labels_batch, len(TRIO))

    return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def pick(rows):
    remap = {old: new for new, old in enumerate(TRIO)}
    return [(p, remap[l]) for p, l in rows if l in remap]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "five-trio-models")
    parser.add_argument("--init", type=Path,
                        default=Path(__file__).parent / "five-v13-models" / "best_accuracy.keras")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1414)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    train_rows, validation_rows, _ = group_splits(args.crop)
    tr, va = pick(train_rows), pick(validation_rows)
    print(f"trio train={len(tr)} val={len(va)} size={args.size}", flush=True)
    print("train counts:", dict(Counter(l for _, l in tr)), flush=True)

    train_ds = dataset(tr, True, args.size)
    val_ds = dataset(va, False, args.size)
    args.output.mkdir(parents=True, exist_ok=True)

    model, backbone = build(args.size)
    if args.init.exists():
        source = tf.keras.models.load_model(args.init, compile=False)
        copied = copy_weights(source, model)
        print(f"copied {copied} layers from {args.init}", flush=True)

    backbone.trainable = True
    for i, layer in enumerate(backbone.layers):
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
    n_trainable = sum(int(tf.size(v)) for v in model.trainable_variables)
    print(f"trainable params={n_trainable}", flush=True)

    steps = len(tr) // 32
    schedule = tf.keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=args.epochs * steps, alpha=0.02)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=schedule, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    best_path = args.output / "best_accuracy.keras"
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max",
                                               save_best_only=True),
            tf.keras.callbacks.CSVLogger(str(args.output / "history.csv")),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                             patience=args.patience, restore_best_weights=True),
        ],
    )
    best = tf.keras.models.load_model(best_path, compile=False)
    metrics = best.evaluate(val_ds, return_dict=True)
    print(f"specialist final val: {metrics}", flush=True)
    print(f"epochs ran: {len(history.history['loss'])}", flush=True)
    best.save(args.output / "aircraft.keras")
    (args.output / "training.json").write_text(json.dumps({
        "classes": NAMES, "image_size": args.size, "init": str(args.init),
        "epochs_ran": len(history.history["loss"]),
        "validation_metrics": {k: float(v) for k, v in metrics.items()},
        "test_used_for_selection": False,
    }, indent=2))


if __name__ == "__main__":
    main()
