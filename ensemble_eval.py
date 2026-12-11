"""Collect validation probabilities from several checkpoints and blend them.

Usage:
  python ensemble_eval.py --model five-v11-models/best_accuracy.keras:224 \
                          --model five-v13-models/best_accuracy.keras:320
Add --scales to give each model extra inference sizes (weights are shared).
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits
from train_five_v8 import build_model
from train_five_v13 import copy_weights, report


def model_at(checkpoint, size, cache):
    if size in cache:
        return cache[size]
    model, _ = build_model("efficientnetv2b0", size)
    copy_weights(checkpoint, model)
    cache[size] = model
    return model


def probs_for(checkpoint, size, rows, scales, cache, batch=32):
    model = model_at(checkpoint, size, cache)
    paths = [p for p, _ in rows]
    total = np.zeros((len(rows), len(LABELS)), dtype=np.float64)
    for scale in scales:
        m = model_at(checkpoint, scale, cache)
        ds = tf.data.Dataset.from_tensor_slices(paths)

        def load(path):
            image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            return tf.image.resize(image, (scale, scale), antialias=True)

        ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
        chunks = []
        for chunk in ds:
            stacked = tf.concat([chunk, tf.image.flip_left_right(chunk)], axis=0)
            p = m(stacked, training=False).numpy()
            chunks.append((p[: len(chunk)] + p[len(chunk):]) / 2)
        total += np.concatenate(chunks)
    return total / len(scales)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True,
                        help="path:size")
    parser.add_argument("--scales", type=int, nargs="*", default=None,
                        help="extra inference scales per model (defaults to its size)")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--save", type=Path, default=Path("ensemble_val_probs.npz"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[
        1 if args.split == "validation" else 2
    ]
    labels = np.array([l for _, l in rows])
    all_probs = []
    for spec in args.model:
        path, size = spec.rsplit(":", 1)
        size = int(size)
        checkpoint = tf.keras.models.load_model(path, compile=False)
        scales = args.scales if args.scales else [size]
        cache = {}
        p = probs_for(checkpoint, size, rows, scales, cache)
        acc = float((p.argmax(1) == labels).mean())
        print(f"{path} @ {scales}: acc={acc:.4f}", flush=True)
        all_probs.append(p)

    probs = np.stack(all_probs)
    np.savez(args.save, probs=probs, labels=labels)
    names = list(LABELS.values())

    best = (0, None)
    for weights in itertools.product(np.linspace(0, 1, 11), repeat=len(probs) - 1):
        if sum(weights) > 1:
            continue
        w = np.array(list(weights) + [1 - sum(weights)])
        blended = np.tensordot(w, probs, axes=1)
        acc = float((blended.argmax(1) == labels).mean())
        if acc > best[0]:
            best = (acc, w)
    w = best[1]
    blended = np.tensordot(w, probs, axes=1)
    print(f"best blend weights={np.round(w, 2).tolist()} acc={best[0]:.4f}", flush=True)
    report(blended.argmax(1), labels)
    eq = probs.mean(0)
    print(f"equal-weight acc={float((eq.argmax(1) == labels).mean()):.4f}", flush=True)


if __name__ == "__main__":
    main()
