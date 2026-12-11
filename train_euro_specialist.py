"""Eurofighter detector: P(Eurofighter) vs every other class, at 384px.

The 5-class generalist is strong everywhere except Eurofighter (canard-delta
confusion with the F-15/F-16/F/A-18). A binary detector trained only on that
decision can spend its full capacity on it; its output s is fused back into the
generalist's Eurofighter probability with fuse_euro.py.

Training uses all Eurofighter crops plus a class-balanced negative sample, and
validation uses every crop of the four non-Eurofighter classes so AUC/recall are
measured on the real, unbalanced distribution.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits
from train_five_v13 import copy_weights


POS_KEY = "EF2000"
KEYS = list(LABELS)


def build(size):
    backbone = tf.keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", pooling="avg")
    backbone.trainable = False
    L = tf.keras.layers
    inputs = L.Input((size, size, 3))
    x = L.RandomFlip("horizontal")(inputs)
    x = L.RandomRotation(0.08, fill_mode="reflect")(x)
    x = L.RandomZoom(0.20, fill_mode="reflect")(x)
    x = L.RandomTranslation(0.08, 0.08, fill_mode="reflect")(x)
    x = L.RandomContrast(0.15)(x)
    x = backbone(x)
    x = L.Dropout(0.30)(x)
    x = L.Dense(256, activation="relu", name="euro_dense")(x)
    x = L.Dropout(0.30)(x)
    out = L.Dense(1, activation="sigmoid", name="euro_out")(x)
    return tf.keras.Model(inputs, out), backbone


def dataset(rows, training, size, shuffle_seed=42):
    paths = np.array([p for p, _ in rows])
    labels = np.array([l for _, l in rows], dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def read(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (size, size), antialias=True)
        return tf.cast(image, tf.float32), label

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(len(rows), seed=shuffle_seed, reshuffle_each_iteration=True)
    ds = ds.batch(32)

    def prepare(images, labels_batch):
        if training:
            images = tf.image.random_brightness(images, 0.10 * 255)
        return images, labels_batch

    return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def sample_train(rows, rng, neg_ratio, seed=42):
    pos_index = KEYS.index(POS_KEY)
    by_class = {}
    for path, label in rows:
        by_class.setdefault(label, []).append(path)
    positives = [(p, 1.0) for p in by_class.pop(pos_index)]
    per_class = max(1, int(round(len(positives) * neg_ratio / (len(KEYS) - 1))))
    picked = []
    for label, items in sorted(by_class.items()):
        take = min(len(items), per_class)
        idx = rng.choice(len(items), size=take, replace=False)
        picked.extend((items[i], 0.0) for i in sorted(idx))
    out = positives + picked
    order = rng.permutation(len(out))
    return [out[i] for i in order], {KEYS[k]: len(v) for k, v in sorted(by_class.items())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "euro-specialist-models")
    parser.add_argument("--init", type=Path,
                        default=Path(__file__).parent / "five-v15-models" / "best_accuracy.keras")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--neg-ratio", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_rows, val_rows, _ = group_splits(args.crop)
    tr, negatives = sample_train(train_rows, rng, args.neg_ratio)
    va = [(p, 1.0 if l == KEYS.index(POS_KEY) else 0.0) for p, l in val_rows]
    n_pos = sum(1 for _, l in tr if l > 0.5)
    n_val_pos = sum(1 for _, l in va if l > 0.5)
    print(f"specialist train={len(tr)} (pos={n_pos}) val={len(va)} (pos={n_val_pos}) "
          f"size={args.size} negatives={negatives}", flush=True)

    train_ds = dataset(tr, True, args.size)
    val_ds = dataset(va, False, args.size)
    args.output.mkdir(parents=True, exist_ok=True)

    model, backbone = build(args.size)
    if args.init.exists():
        source = tf.keras.models.load_model(args.init, compile=False)
        copied = copy_weights(source, model)
        print(f"copied {copied} layers from {args.init}", flush=True)

    backbone.trainable = True
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    n_trainable = sum(int(tf.size(v)) for v in model.trainable_variables)
    print(f"trainable params={n_trainable}", flush=True)

    steps = max(1, len(tr) // 32)
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        args.lr, decay_steps=args.epochs * steps, alpha=0.02)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=schedule, weight_decay=1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                 tf.keras.metrics.AUC(name="auc"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.Precision(name="precision")],
    )
    best_path = args.output / "best_accuracy.keras"
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_auc", mode="max",
                                               save_best_only=True),
            tf.keras.callbacks.CSVLogger(str(args.output / "history.csv")),
            tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                             patience=args.patience,
                                             restore_best_weights=True),
        ],
    )
    best = tf.keras.models.load_model(best_path, compile=False)
    best.compile(loss=tf.keras.losses.BinaryCrossentropy(),
                 metrics=[tf.keras.metrics.AUC(name="auc"),
                          tf.keras.metrics.Recall(name="recall")])
    metrics = best.evaluate(val_ds, return_dict=True)
    print(f"specialist final val: {metrics}", flush=True)
    print(f"epochs ran: {len(history.history['loss'])}", flush=True)
    (args.output / "training.json").write_text(json.dumps({
        "positive": LABELS[POS_KEY],
        "negatives": "all other classes (class-balanced sample)",
        "image_size": args.size,
        "init": str(args.init),
        "epochs_ran": len(history.history["loss"]),
        "validation_metrics": {k: float(v) for k, v in metrics.items()},
        "test_used_for_selection": False,
    }, indent=2))


if __name__ == "__main__":
    main()
