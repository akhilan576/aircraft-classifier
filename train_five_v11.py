"""v11: continue fine-tuning from a v8 checkpoint with MixUp + stronger augmentation.

Rationale: v8 reaches ~80% val with ~86% train; the gap is generalization to unseen
source photos, so the next stage raises augmentation strength rather than capacity.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

from config import LABELS
from split_data import group_splits
from train_five_v8 import build_model, set_fine_tune


def make_dataset(rows, training, size, class_weights, mixup_alpha):
    paths, labels = zip(*rows)
    weights = [class_weights[l] for l in labels]
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels), weights))
    if training:
        ds = ds.shuffle(len(rows), seed=42, reshuffle_each_iteration=True)

    def read(path, label, weight):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (size, size), antialias=True)
        image = tf.image.random_flip_left_right(image)
        if training:
            image = tf.image.random_contrast(image, 0.8, 1.2)
            image = tf.image.random_brightness(image, 0.12 * 255)
        return image, tf.one_hot(label, len(LABELS)), weight

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32)

    if training and mixup_alpha > 0:
        def mixup(images, labels_batch, weight_batch):
            lam = tf.random.uniform([], 1.0 - mixup_alpha, 1.0)
            perm = tf.random.shuffle(tf.range(tf.shape(images)[0]))
            images = lam * images + (1 - lam) * tf.gather(images, perm)
            labels_batch = lam * labels_batch + (1 - lam) * tf.gather(labels_batch, perm)
            weight_batch = lam * weight_batch + (1 - lam) * tf.gather(weight_batch, perm)
            return images, labels_batch, weight_batch

        ds = ds.map(mixup, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).parent / "five-v8-models" / "best_accuracy.keras")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "five-v11-models")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--unfreeze-last", type=int, default=50)
    parser.add_argument("--mixup", type=float, default=0.2)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(9001)
    train_rows, validation_rows, test_rows = group_splits(args.crop)
    counts = Counter(label for _, label in train_rows)
    freqs = [counts[i] for i in range(len(LABELS))]
    mean = sum(freqs) / len(freqs)
    class_weights = [(mean / c) ** 0.5 for c in freqs]

    source = tf.keras.models.load_model(args.checkpoint, compile=False)
    model, backbone = build_model("efficientnetv2b0", args.size)
    by_name = {layer.name: layer for layer in model.layers}
    copied = 0
    for layer in source.layers:
        target = by_name.get(layer.name)
        if target is None or not layer.get_weights():
            continue
        weights = layer.get_weights()
        if all(a.shape == b.shape for a, b in zip(weights, target.get_weights())):
            target.set_weights(weights)
            copied += 1
    print(f"copied {copied} layers from {args.checkpoint}", flush=True)

    set_fine_tune(backbone, args.unfreeze_last)
    args.output.mkdir(parents=True, exist_ok=True)
    train_ds = make_dataset(train_rows, True, args.size, class_weights, args.mixup)
    val_ds = make_dataset(validation_rows, False, args.size, class_weights, 0)
    steps = len(train_rows) // 32
    schedule = tf.keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=args.epochs * steps)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(args.output / "best_accuracy.keras",
                                               monitor="val_accuracy", mode="max", save_best_only=True),
            tf.keras.callbacks.CSVLogger(str(args.output / "history.csv")),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                             patience=8, restore_best_weights=True),
        ],
    )
    best = tf.keras.models.load_model(args.output / "best_accuracy.keras", compile=False)
    best.compile(loss=tf.keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])
    metrics = best.evaluate(val_ds, return_dict=True)
    print(f"FINAL v11 val: {metrics}", flush=True)
    best.save(args.output / "aircraft.keras")
    (args.output / "training.json").write_text(json.dumps({
        "classes": list(LABELS), "backbone": "efficientnetv2b0", "image_size": args.size,
        "resumed_from": str(args.checkpoint), "mixup_alpha": args.mixup,
        "split_sizes": [len(train_rows), len(validation_rows), len(test_rows)],
        "validation_metrics": {k: float(v) for k, v in metrics.items()},
        "epochs_ran": len(history.history["loss"]),
        "test_used_for_selection": False,
    }, indent=2))


if __name__ == "__main__":
    main()
