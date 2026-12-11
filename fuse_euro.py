"""Fuse the 5-class generalist with the Eurofighter detector.

  p[euro]   *= s**w
  p[other]  *= (1-s)**w

w is chosen on grouped validation to maximise the *worst* per-class recall (the
actual 95%-per-class gate), with overall accuracy as the tie-break. The held-out
test split is only used with the frozen w.
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from per_class_95 import load_rows, probabilities
from train_euro_specialist import build as build_specialist
from train_five_v13 import copy_weights, report


EURO = list(LABELS).index("EF2000")


def specialist_probabilities(model, rows, sizes, batch=32):
    paths = [p for p, _ in rows]
    total = np.zeros((len(paths), 1), dtype=np.float64)
    cache = {}
    for size in sizes:
        if size == int(model.input_shape[1]):
            net = model
        else:
            if size not in cache:
                net, _ = build_specialist(size)
                copy_weights(model, net)
                cache[size] = net
            net = cache[size]
        ds = tf.data.Dataset.from_tensor_slices(paths)

        def read(path):
            image = tf.io.decode_image(tf.io.read_file(path), channels=3,
                                       expand_animations=False)
            image.set_shape([None, None, 3])
            return tf.image.resize(image, (size, size), antialias=True)

        ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
        out = []
        for chunk in ds:
            stacked = tf.concat([chunk, tf.image.flip_left_right(chunk)], axis=0)
            p = net(stacked, training=False).numpy().reshape(-1)
            out.append((p[: len(chunk)] + p[len(chunk):]) / 2)
        total[:, 0] += np.concatenate(out)
    return total[:, 0] / len(sizes)


def fuse(general, specialist, w):
    p = general.copy()
    s = np.clip(specialist, 1e-6, 1 - 1e-6)
    p[:, EURO] *= s ** w
    others = [i for i in range(p.shape[1]) if i != EURO]
    p[:, others] *= ((1 - s) ** w)[:, None]
    p /= p.sum(1, keepdims=True)
    return p


def per_class(probs, truth):
    pred = probs.argmax(1)
    return [float((pred[truth == i] == i).mean()) for i in range(len(LABELS))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generalist", type=Path,
                        default=Path(__file__).parent / "five-v15-models" / "best_accuracy.keras")
    parser.add_argument("--specialist", type=Path,
                        default=Path(__file__).parent / "euro-specialist-models" / "best_accuracy.keras")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--bad-list", type=Path, default=None)
    parser.add_argument("--frozen-w", type=float, default=None)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    rows = load_rows(args.split)
    truth = np.array([label for _, label in rows])
    names = list(LABELS.values())

    g_model = tf.keras.models.load_model(args.generalist, compile=False)
    gsize = int(g_model.input_shape[1])
    gsizes = sorted({max(64, gsize - 32), gsize, gsize + 32}) if args.tta else [gsize]
    g = probabilities(g_model, rows, gsizes)

    s_model = tf.keras.models.load_model(args.specialist, compile=False)
    ssize = int(s_model.input_shape[1])
    ssizes = sorted({ssize - 32, ssize, ssize + 32}) if args.tta else [ssize]
    s = specialist_probabilities(s_model, rows, ssizes)

    print(f"split={args.split} n={len(rows)} generalist sizes={gsizes} specialist sizes={ssizes}")
    print(f"generalist overall={(g.argmax(1) == truth).mean():.2%} per-class="
          + ", ".join(f"{n.split()[0]} {v:.1%}" for n, v in zip(names, per_class(g, truth))))
    mask = truth == EURO
    from sklearn.metrics import roc_auc_score
    print(f"specialist AUC={roc_auc_score(mask, s):.4f} "
          f"recall@0.5={float((s[mask] >= 0.5).mean()):.2%} "
          f"FPrate@0.5={float((s[~mask] >= 0.5).mean()):.2%}", flush=True)

    grid = np.linspace(0, 1.5, 16)
    if args.frozen_w is not None:
        grid = [args.frozen_w]
    best = None
    for w in grid:
        p = fuse(g, s, w)
        recalls = per_class(p, truth)
        worst = min(recalls)
        acc = float((p.argmax(1) == truth).mean())
        print(f"w={w:.2f} acc={acc:.4f} worst={worst:.3f} per-class="
              + ", ".join(f"{v:.3f}" for v in recalls), flush=True)
        key = (worst, acc)
        if best is None or key > best[0]:
            best = (key, float(w))

    w = best[1]
    print(f"\nBEST w={w:.2f} (val worst-class recall={best[0][0]:.3f}, acc={best[0][1]:.4f})")
    p = fuse(g, s, w)
    report(p.argmax(1), truth)

    def show(tag, keep):
        pp, tt = p[keep], truth[keep]
        acc = float((pp.argmax(1) == tt).mean())
        rec = per_class(pp, tt)
        print(f"{tag:8} n={int(keep.sum()):4d} acc={acc:.2%} per-class="
              + ", ".join(f"{n.split()[0]} {v:.1%}" for n, v in zip(names, rec))
              + f"  ALL>95%={'YES' if min(rec) > 0.95 else 'NO'}")

    show("raw", np.ones(len(truth), bool))
    if args.bad_list and args.bad_list.exists():
        bad = {line.strip() for line in args.bad_list.read_text(encoding="utf-8").splitlines()
               if line.strip()}
        keep = np.array([path not in bad for path, _ in rows])
        print(f"\n(excluding {int((~keep).sum())} audited-bad crops)")
        show("curated", keep)

    if args.save:
        np.savez(args.save, probs=p, truth=truth, generalist=g, specialist=s,
                 paths=np.array([path for path, _ in rows]), w=np.array([w]))
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
