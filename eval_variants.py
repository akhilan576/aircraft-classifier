"""Evaluate one checkpoint under several input geometries (size / aspect handling) on validation."""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits


def run(model, paths, labels, size, pad, tta):
    def load(path):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        if pad:
            return tf.image.resize_with_pad(image, size, size, antialias=True)
        return tf.image.resize(image, (size, size), antialias=True)

    ds = tf.data.Dataset.from_tensor_slices(list(paths)).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    probs = []
    for batch in ds:
        if tta:
            stacked = tf.concat([batch, tf.image.flip_left_right(batch)], axis=0)
            p = model(stacked, training=False).numpy()
            p = (p[: len(batch)] + p[len(batch):]) / 2
        else:
            p = model(batch, training=False).numpy()
        probs.append(p)
    probs = np.concatenate(probs)
    pred = probs.argmax(1)
    acc = float((pred == labels).mean())
    n = len(LABELS)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    recall = [round(float(cm[i, i] / cm[i].sum()), 3) for i in range(n)]
    print(f"size={size} pad={pad} tta={tta}: acc={acc:.4f} ({int((pred == labels).sum())}/{len(labels)}) recall={recall}", flush=True)
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[224, 288, 320, 384])
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[1]
    paths, labels = zip(*rows)
    labels = np.asarray(labels)
    model = tf.keras.models.load_model(args.model, compile=False)
    for size in args.sizes:
        run(model, paths, labels, size, False, True)
        run(model, paths, labels, size, True, True)


if __name__ == "__main__":
    main()
