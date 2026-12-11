"""Evaluate a .keras checkpoint on the source-grouped validation split, with optional flip TTA."""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--save-misclassified", type=Path, default=None)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[
        1 if args.split == "validation" else 2
    ]
    paths, labels = zip(*rows)
    model = tf.keras.models.load_model(args.model, compile=False)
    size = int(model.input_shape[1])
    print(f"model={args.model} size={size} n={len(rows)}", flush=True)

    def load(path):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (size, size), antialias=True)

    ds = tf.data.Dataset.from_tensor_slices(list(paths)).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(32)

    probs = []
    for batch in ds:
        if args.tta:
            stacked = tf.concat([batch, tf.image.flip_left_right(batch)], axis=0)
            p = model(stacked, training=False).numpy()
            p = (p[: len(batch)] + p[len(batch):]) / 2
        else:
            p = model(batch, training=False).numpy()
        probs.append(p)
    probs = np.concatenate(probs)
    pred = probs.argmax(1)
    labels = np.asarray(labels)
    acc = float((pred == labels).mean())
    print(f"accuracy: {acc:.4f} ({int((pred == labels).sum())}/{len(rows)})", flush=True)

    n = len(LABELS)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    names = list(LABELS.values())
    print("confusion (rows=true, cols=pred):")
    print("".join(f"{name[:10]:>12}" for name in names))
    for i, name in enumerate(names):
        print(f"{name[:12]:12}" + "".join(f"{v:12d}" for v in cm[i]))
    print("per-class recall:", {names[i]: round(cm[i, i] / cm[i].sum(), 3) for i in range(n)})

    if args.save_misclassified:
        args.save_misclassified.mkdir(parents=True, exist_ok=True)
        for path, t, p in zip(paths, labels, pred):
            if t != p:
                name = f"{names[t].replace(' ', '_')}__AS__{names[p].replace(' ', '_')}__{Path(path).name}"
                (args.save_misclassified / name).write_bytes(Path(path).read_bytes())
        print(f"saved misclassified images to {args.save_misclassified}", flush=True)


if __name__ == "__main__":
    main()
