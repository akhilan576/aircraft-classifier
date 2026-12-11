"""Per-class evaluation for one or more saved models (validation split by default).

Usage:
  python evaluate_model.py five-v8-models/best_accuracy.keras --tta
  python evaluate_model.py m1/best_accuracy.keras m2/best_accuracy.keras --ensemble
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
NAMES = list(LABELS.values())


def load_rows(root, split):
    from split_data import group_splits
    train, validation, test = group_splits(root)
    return {"train": train, "validation": validation, "test": test}[split]


PAD = False


def predict(paths, size, tta):
    ds = tf.data.Dataset.from_tensor_slices(list(paths))

    def read(path):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        if PAD:
            return tf.image.resize_with_pad(image, size, size, antialias=True)
        return tf.image.resize(image, (size, size), antialias=True)

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
    out = []
    for batch in ds:
        probs = None
        for variant in ([batch, tf.image.flip_left_right(batch)] if tta else [batch]):
            p = MODEL(variant, training=False).numpy()
            probs = p if probs is None else probs + p
        out.append(probs / (2 if tta else 1))
    return np.concatenate(out, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--crop", type=Path,
                        default=Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--pad", action="store_true", help="resize_with_pad instead of stretch")
    parser.add_argument("--size", type=int, default=None, help="override eval resolution")
    args = parser.parse_args()
    PAD = args.pad

    rows = load_rows(args.crop, args.split)
    paths = [p for p, _ in rows]
    truth = np.array([t for _, t in rows])

    per_model = []
    for model_path in args.models:
        MODEL = tf.keras.models.load_model(model_path, compile=False)
        h, w = MODEL.input_shape[1], MODEL.input_shape[2]
        if args.size:
            h = w = args.size
        print(f"model {model_path} input={h}x{w}", flush=True)
        per_model.append(predict(paths, h, args.tta))

    probs = np.mean(per_model, axis=0) if len(per_model) > 1 else per_model[0]
    preds = probs.argmax(1)
    conf = probs.max(1)

    print(f"\nsplit={args.split} n={len(rows)} models={len(args.models)} tta={args.tta} "
          f"ensemble={len(per_model) > 1}")
    correct = int((preds == truth).sum())
    print(f"Overall accuracy: {correct}/{len(truth)} ({correct / len(truth):.1%})")
    print("\nClass                    Correct  Total  Acc     Conf>=0.5-Acc")
    for i, name in enumerate(NAMES):
        mask = truth == i
        total = int(mask.sum())
        ok = int(((preds == truth) & mask).sum())
        ok_conf = int(((preds == truth) & mask & (conf >= 0.5)).sum())
        acc = ok / total if total else 0.0
        print(f"{name:24} {ok:8} {total:6}  {acc:5.1%}   {ok_conf:5}/{total} ({ok_conf / total:.1%})")

    print("\nConfusion matrix (rows=true, cols=pred):")
    cm = np.zeros((len(NAMES), len(NAMES)), dtype=int)
    for t, p in zip(truth, preds):
        cm[t, p] += 1
    header = "true\\pred".ljust(24) + "".join(f"{n[:9]:>10}" for n in NAMES)
    print(header)
    for i, name in enumerate(NAMES):
        print(name.ljust(24) + "".join(f"{v:10}" for v in cm[i]))

    low = conf < 0.5
    print(f"\nPredictions under 0.5 confidence: {int(low.sum())} "
          f"({low.mean():.1%}); of those, correct={int(((preds == truth) & low).sum())}")
