"""Fuse generalist 5-class probabilities with the F-16/F-22/F-35 specialist.

final[c] = generalist[c] * specialist[c]**alpha  for c in trio, renormalised over
all five classes. alpha tuned on the validation split only.
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits

TRIO = [2, 3, 4]
NAMES = list(LABELS.values())


def probs(model, paths, size, tta=True):
    ds = tf.data.Dataset.from_tensor_slices(paths)

    def read(p):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        return tf.image.resize(img, (size, size), antialias=True)

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    out = []
    for batch in ds:
        if tta:
            r = model(tf.concat([batch, tf.image.flip_left_right(batch)], 0), training=False).numpy()
            out.append((r[: len(batch)] + r[len(batch):]) / 2)
        else:
            out.append(model(batch, training=False).numpy())
    return np.concatenate(out)


ap = argparse.ArgumentParser()
ap.add_argument("--crop", type=Path, default=Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")
ap.add_argument("--generalists", nargs="+", default=["five-v8-models/best_accuracy.keras",
                                                     "five-v11-models/best_accuracy.keras",
                                                     "five-v12-models/best_accuracy.keras"])
ap.add_argument("--specialist", default="five-specialist-models/specialist.keras")
args = ap.parse_args()

rows = group_splits(args.crop)[1]
paths = [p for p, _ in rows]
truth = np.array([t for _, t in rows])

g_all = []
for m in args.generalists:
    model = tf.keras.models.load_model(m, compile=False)
    g_all.append(probs(model, paths, model.input_shape[1]))
    print("loaded", m, "input", model.input_shape[1], flush=True)
G = np.mean(g_all, 0)
base_pred = G.argmax(1)
print(f"generalist ensemble+TTA: {(base_pred == truth).mean():.3%}", flush=True)

sp = tf.keras.models.load_model(args.specialist, compile=False)
S = probs(sp, paths, sp.input_shape[1])
print("specialist loaded", sp.input_shape[1], flush=True)

results = {}
for alpha in (0.0, 0.5, 1.0, 1.5, 2.0):
    F = G.copy()
    for j, c in enumerate(TRIO):
        F[:, c] = G[:, c] * np.power(np.clip(S[:, j], 1e-6, 1), alpha)
    F = F / F.sum(1, keepdims=True)
    acc = (F.argmax(1) == truth).mean()
    results[alpha] = (acc, F)
    print(f"alpha={alpha}: fused={acc:.3%}", flush=True)

best_alpha = max(results, key=lambda a: results[a][0])
acc, F = results[best_alpha]
pred = F.argmax(1)
print(f"\nbest alpha={best_alpha} overall={acc:.3%}")
for i, name in enumerate(NAMES):
    m = truth == i
    print(f"{name:24} {int((pred[m] == i).sum()):4}/{int(m.sum()):4} {(pred[m] == i).mean():.1%}")
