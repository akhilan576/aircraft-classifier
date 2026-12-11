"""Find likely label noise with nearest-class-centroid distances.

Usage:
  python feature_check.py five-v15-models/best_accuracy.keras --out features.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("feature_check.csv"))
    parser.add_argument("--exclude-out", type=Path, default=Path("suspect_train.txt"))
    parser.add_argument("--margin", type=float, default=0.06,
                        help="flag train images whose wrong-class centroid wins by this cosine margin")
    args = parser.parse_args()

    root = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
    train_rows, val_rows, _ = group_splits(root)
    rows = train_rows + val_rows
    split = np.array(["train"] * len(train_rows) + ["val"] * len(val_rows))
    truth = np.array([label for _, label in rows])
    paths = [path for path, _ in rows]
    names = list(LABELS.values())

    model = tf.keras.models.load_model(args.model, compile=False)
    size = int(model.input_shape[1])
    layer = next(l for l in reversed(model.layers)
                 if isinstance(l, tf.keras.layers.Dense) and l.units != len(LABELS))
    extractor = tf.keras.Model(model.input, layer.output)

    ds = tf.data.Dataset.from_tensor_slices(paths)

    def read(path):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (size, size), antialias=True)

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
    feats = np.concatenate([extractor(batch, training=False).numpy() for batch in ds])
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
    print(f"features {feats.shape} from layer {layer.name}")

    train_mask = split == "train"
    centroids = np.stack([feats[train_mask & (truth == i)].mean(0) for i in range(len(names))])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
    sims = feats @ centroids.T
    nearest = sims.argmax(1)
    own = sims[np.arange(len(feats)), truth]
    best = sims.max(1)
    margin = best - own

    for part in ("train", "val"):
        mask = split == part
        print(f"\n{part}: nearest-centroid accuracy {float((nearest[mask] == truth[mask]).mean()):.3f} "
              f"n={int(mask.sum())}")
        for i, name in enumerate(names):
            m = mask & (truth == i)
            print(f"  {name:26} n={int(m.sum()):4d} own={own[m].mean():.3f} "
                  f"nearest-ok={float((nearest[m] == i).mean()):.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "split", "true", "nearest", "own_cos", "best_cos", "margin"])
        for path, part, t, n, o, b, m in zip(paths, split, truth, nearest, own, best, margin):
            writer.writerow([path, part, names[t], names[n], f"{o:.4f}", f"{b:.4f}", f"{m:.4f}"])
    print(f"\nwrote {args.out}")

    suspects = [(margin[i], paths[i]) for i in range(len(paths))
                if split[i] == "train" and nearest[i] != truth[i] and margin[i] > args.margin]
    suspects.sort(reverse=True)
    args.exclude_out.write_text("\n".join(path for _, path in suspects), encoding="utf-8")
    print(f"train suspects (wrong centroid, margin>{args.margin}): {len(suspects)} -> {args.exclude_out}")


if __name__ == "__main__":
    main()
