"""Fuse a 5-class generalist (or average of several) with the trio specialist.

The specialist replaces the relative probabilities of F-16/F-22/F-35 while the
generalist keeps its total probability mass in that trio, so B-2/F-14 decisions
are unchanged. The fusion weight is tuned on the grouped validation split.
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits
from train_five_v13 import copy_weights, report
from train_five_v8 import build_model
from train_trio_v14 import TRIO as TRIO_INDEX


def probs_for(path, size, rows, batch=32):
    model = tf.keras.models.load_model(path, compile=False)
    paths = [p for p, _ in rows]
    ds = tf.data.Dataset.from_tensor_slices(paths)

    def load(p):
        image = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (size, size), antialias=True)

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    chunks = []
    for chunk in ds:
        stacked = tf.concat([chunk, tf.image.flip_left_right(chunk)], axis=0)
        p = model(stacked, training=False).numpy()
        chunks.append((p[: len(chunk)] + p[len(chunk):]) / 2)
    return np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generalist", action="append", required=True, help="path:size")
    parser.add_argument("--specialist", required=True, help="path:size")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--save", type=Path, default=Path("fusion_val_probs.npz"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[
        1 if args.split == "validation" else 2
    ]
    labels = np.array([l for _, l in rows])

    generalists = []
    for spec in args.generalist:
        path, size = spec.rsplit(":", 1)
        p = probs_for(path, int(size), rows)
        print(f"generalist {path}: acc={float((p.argmax(1) == labels).mean()):.4f}", flush=True)
        generalists.append(p)
    g = np.mean(generalists, axis=0)
    print(f"generalist mean: acc={float((g.argmax(1) == labels).mean()):.4f}", flush=True)

    spath, ssize = args.specialist.rsplit(":", 1)
    s = probs_for(spath, int(ssize), rows)
    trio_labels = {old: new for new, old in enumerate(TRIO_INDEX)}
    mask = np.isin(labels, list(trio_labels))
    s_acc = float((s[mask].argmax(1) == np.array([trio_labels[l] for l in labels[mask]])).mean())
    print(f"specialist {spath} on trio subset: acc={s_acc:.4f} (n={int(mask.sum())})", flush=True)

    eps = 1e-9
    trio = list(TRIO_INDEX)
    best = (0.0, 0.0)
    for w in np.linspace(0, 1, 21):
        p = g.copy()
        gt = p[:, trio]
        fused = np.exp((1 - w) * np.log(gt + eps) + w * np.log(s + eps))
        fused /= fused.sum(1, keepdims=True)
        p[:, trio] = fused * gt.sum(1, keepdims=True)
        p /= p.sum(1, keepdims=True)
        acc = float((p.argmax(1) == labels).mean())
        if acc > best[0]:
            best = (acc, float(w))
        print(f"w={w:.2f} acc={acc:.4f}", flush=True)

    w = best[1]
    p = g.copy()
    gt = p[:, trio]
    fused = np.exp((1 - w) * np.log(gt + eps) + w * np.log(s + eps))
    fused /= fused.sum(1, keepdims=True)
    p[:, trio] = fused * gt.sum(1, keepdims=True)
    p /= p.sum(1, keepdims=True)
    np.savez(args.save, probs=p, labels=labels, specialist=s, generalist=g)
    print(f"BEST w={w:.2f} acc={best[0]:.4f}", flush=True)
    report(p.argmax(1), labels)


if __name__ == "__main__":
    main()
