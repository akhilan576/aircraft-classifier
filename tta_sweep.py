"""Evaluate one checkpoint across input sizes and cumulative TTA combinations.

EfficientNetV2 is fully convolutional, so the 320px v15 weights can be run at
352/384/448 without retraining. Some Eurofighter misses are small/distant
aircraft where extra pixels may be decisive. Prints overall + per-class recall
for each size and for the running average of the best sizes.
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from per_class_95 import load_rows, probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--sizes", default="256,288,320,352,384,448")
    parser.add_argument("--bad-list", type=Path, default=None)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    rows = load_rows(args.split)
    truth = np.array([label for _, label in rows])
    names = list(LABELS.values())
    keep = np.ones(len(truth), bool)
    if args.bad_list and args.bad_list.exists():
        bad = {line.strip() for line in args.bad_list.read_text(encoding="utf-8").splitlines()
               if line.strip()}
        keep = np.array([path not in bad for path, _ in rows])
        print(f"curated {int(keep.sum())}/{len(keep)}")
    model = tf.keras.models.load_model(args.model, compile=False)
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]

    stack = []
    for size in sizes:
        p = probabilities(model, rows, [size])
        stack.append(p)
        pred = p.argmax(1)
        rec = [float((pred[truth == i] == i).mean()) for i in range(len(names))]
        rec_keep = [float((pred[keep & (truth == i)] == i).mean()) for i in range(len(names))]
        print(f"{size:4d} raw acc={(pred == truth).mean():.4f} worst={min(rec):.3f} "
              + " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, rec))
              + f" | curated acc={(pred[keep] == truth[keep]).mean():.4f} "
              f"worst={min(rec_keep):.3f} "
              + " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, rec_keep)),
              flush=True)

    print("\ncumulative TTA (mean of first k sizes):")
    running = np.zeros_like(stack[0])
    for k, p in enumerate(stack, start=1):
        running += p
        avg = running / k
        pred = avg.argmax(1)
        rec = [float((pred[truth == i] == i).mean()) for i in range(len(names))]
        rec_keep = [float((pred[keep & (truth == i)] == i).mean()) for i in range(len(names))]
        print(f"{sizes[k - 1]:4d} raw acc={(pred == truth).mean():.4f} worst={min(rec):.3f} "
              f"curated acc={(pred[keep] == truth[keep]).mean():.4f} "
              f"curated worst={min(rec_keep):.3f} EF={rec_keep[names.index('Eurofighter Typhoon')]:.3f}",
              flush=True)

    if args.save:
        np.savez(args.save, probs=np.mean(stack, axis=0), truth=truth, sizes=np.array(sizes),
                 paths=np.array([path for path, _ in rows]))
        print(f"saved mean-of-{len(sizes)} to {args.save}")


if __name__ == "__main__":
    main()
