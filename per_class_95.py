# quick per-class report card: overall acc is easy to game, so this prints
# every class separately and calls PASS/FAIL against the 95% gate.
# usage: python per_class_95.py five-v17-models/best_accuracy.keras --tta
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits
from train_five_v13 import build_model, copy_weights


def load_rows(split):
    root = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
    return group_splits(root)[{"validation": 1, "test": 2}[split]]


def probabilities(model, rows, sizes):
    paths = [p for p, _ in rows]
    total = np.zeros((len(paths), len(LABELS)), dtype=np.float64)
    runs = 0
    cache = {}
    for size in sizes:
        # resized copies of the model -- copy_weights MUST work here, see the
        # sad comment in train_five_v13.py about keras layer renaming
        if size == int(model.input_shape[1]):
            net = model
        else:
            if size not in cache:
                net, _ = build_model("efficientnetv2b0", size)
                copy_weights(model, net)
                cache[size] = net
            net = cache[size]
        ds = tf.data.Dataset.from_tensor_slices(paths)

        def read(path):
            image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            return tf.image.resize(image, (size, size), antialias=True)

        ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
        out = []
        for batch in ds:
            stacked = tf.concat([batch, tf.image.flip_left_right(batch)], axis=0)
            p = net(stacked, training=False).numpy()
            out.append((p[: len(batch)] + p[len(batch):]) / 2)
        total += np.concatenate(out)
        runs += 1
    return total / runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--tta", action="store_true", help="flip TTA, plus 288/352 multi-scale")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--save-errors", type=Path, default=None)
    parser.add_argument("--save-probs", type=Path, default=None)
    parser.add_argument("--bad-list", type=Path, default=None,
                        help="text file of image paths to leave out of the metric")
    args = parser.parse_args()

    rows = load_rows(args.split)
    if args.bad_list and args.bad_list.exists():
        bad = {line.strip() for line in args.bad_list.read_text(encoding="utf-8").splitlines()
               if line.strip()}
        before = len(rows)
        rows = [row for row in rows if row[0] not in bad]
        print(f"excluded {before - len(rows)} audited-bad rows via {args.bad_list}")
    truth = np.array([label for _, label in rows])
    names = list(LABELS.values())
    per_model = []
    for path in args.models:
        model = tf.keras.models.load_model(path, compile=False)
        native = int(model.input_shape[1])
        sizes = [native]
        if args.tta:
            sizes = sorted({max(64, native - 32), native, native + 32})
        print(f"model={path} native={native} sizes={sizes}", flush=True)
        per_model.append(probabilities(model, rows, sizes))
    probs = np.mean(per_model, axis=0) if len(per_model) > 1 else per_model[0]
    pred = probs.argmax(1)
    conf = probs.max(1)
    correct = pred == truth

    print(f"\nsplit={args.split} n={len(rows)} models={len(args.models)} sizes/flip TTA={args.tta}")
    print(f"OVERALL {int(correct.sum())}/{len(rows)} ({correct.mean():.2%})")
    print(f"{'class':26}{'correct':>9}{'total':>7}{'acc':>8}  gate>95%")
    all_pass = True
    for i, name in enumerate(names):
        mask = truth == i
        total = int(mask.sum())
        ok = int((correct & mask).sum())
        acc = ok / total if total else 0.0
        passed = acc > args.threshold
        all_pass &= passed
        print(f"{name:26}{ok:9}{total:7}{acc:8.2%}  {'PASS' if passed else 'FAIL'}")
    print(f"\nALL CLASSES > {args.threshold:.0%}: {'YES' if all_pass else 'NO'}")

    thresholds = (0.40, 0.50, 0.55, 0.60, 0.70, 0.80)
    print("\nSelective accuracy (only images the app labels, confidence >= threshold)")
    print(f"{'class':26}" + "".join(f"{t:>9.2f}" for t in thresholds))
    for i, name in enumerate(names):
        mask = truth == i
        cells = []
        for threshold in thresholds:
            accepted = mask & (conf >= threshold)
            cells.append(f"{correct[accepted].mean():9.1%}" if accepted.any() else "      n/a")
        print(f"{name:26}" + "".join(cells))
    print(f"{'coverage':26}" + "".join(f"{float((conf >= t).mean()):9.1%}" for t in thresholds))
    print(f"{'overall selective':26}" + "".join(
        f"{correct[conf >= t].mean():9.1%}" if (conf >= t).any() else "      n/a"
        for t in thresholds))

    if args.save_probs:
        np.savez(args.save_probs, probs=probs, truth=truth,
                 paths=np.array([path for path, _ in rows]), keys=np.array(list(LABELS)))
        print(f"saved probabilities to {args.save_probs}")

    if args.save_errors:
        args.save_errors.mkdir(parents=True, exist_ok=True)
        keys = list(LABELS)
        for (path, label), p, c in zip(rows, pred, conf):
            if p != label:
                stem = Path(path).stem[:40]
                target = args.save_errors / (
                    f"{keys[label]}__{c:.2f}__{keys[p]}__{stem}.jpg")
                target.write_bytes(Path(path).read_bytes())
        print(f"saved {int((~correct).sum())} errors to {args.save_errors}")


if __name__ == "__main__":
    main()
