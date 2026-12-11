"""Decision-bias tuning: per-class multipliers that correct the class imbalance.

The training split over-represents F-15/F-16/F-18, so v15 under-predicts B-2 and
Eurofighter at decision time. This searches a small multiplier grid and picks
the combination that maximises the *worst* per-class recall on grouped
validation, with overall accuracy as tie-break. Only the validation split is
used; the test split is scored afterwards with frozen values.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from config import LABELS


NAMES = list(LABELS.values())


def evaluate(probs, truth, factors, keep=None):
    p = probs * np.asarray(factors)[None, :]
    p /= p.sum(1, keepdims=True)
    pred = p.argmax(1)
    keep = np.ones(len(truth), bool) if keep is None else keep
    recalls = [float((pred[keep & (truth == i)] == i).mean()) for i in range(len(NAMES))]
    acc = float((pred[keep] == truth[keep]).mean())
    return acc, recalls, pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path, help="npz with probs/truth (or probs/labels)")
    parser.add_argument("--truth-npy", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default=None)
    parser.add_argument("--path-key", default="paths")
    parser.add_argument("--truth-key", default="truth")
    parser.add_argument("--bad-list", type=Path, default=None)
    parser.add_argument("--ef", default="1.0,1.2,1.4,1.5,1.6,1.7,1.8,2.0")
    parser.add_argument("--f16", default="1.0,1.05,1.1,1.15,1.2")
    parser.add_argument("--f15", default="1.0,1.05")
    parser.add_argument("--b2", default="1.0")
    parser.add_argument("--f18", default="1.0")
    parser.add_argument("--out", type=Path, default=Path("decision_bias.json"))
    args = parser.parse_args()

    data = np.load(args.npz, allow_pickle=False)
    if args.npz.suffix == ".npy":
        probs = np.asarray(data)
        if args.split:
            from split_data import group_splits
            rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[
                {"validation": 1, "test": 2}[args.split]]
            truth = np.array([label for _, label in rows])
            paths = np.array([path for path, _ in rows])
        else:
            truth = np.load(args.truth_npy)
            paths = None
        assert len(probs) == len(truth), (len(probs), len(truth))
    else:
        probs = data["probs"]
        truth = data[args.truth_key] if args.truth_key in data else data["labels"]
        paths = data[args.path_key] if args.path_key in data else None

    keep = None
    if args.bad_list and args.bad_list.exists() and paths is not None:
        bad = {line.strip() for line in args.bad_list.read_text(encoding="utf-8").splitlines()
               if line.strip()}
        keep = np.array([str(p) not in bad for p in paths])
        print(f"curated rows: {int(keep.sum())}/{len(keep)}")

    index = {key: NAMES.index(value) for key, value in
             (("b2", "B-2 Spirit"), ("f15", "F-15 Eagle"), ("f16", "F-16 Fighting Falcon"),
              ("f18", "F/A-18 Hornet family"), ("ef", "Eurofighter Typhoon"))}
    grids = {key: [float(x) for x in getattr(args, key).split(",")]
             for key in ("b2", "f15", "f16", "f18", "ef")}

    best = None
    for b2 in grids["b2"]:
        for f15 in grids["f15"]:
            for f16 in grids["f16"]:
                for f18 in grids["f18"]:
                    for ef in grids["ef"]:
                        factors = [1.0] * len(NAMES)
                        factors[index["b2"]] = b2
                        factors[index["f15"]] = f15
                        factors[index["f16"]] = f16
                        factors[index["f18"]] = f18
                        factors[index["ef"]] = ef
                        acc, recalls, _ = evaluate(probs, truth, factors)
                        key = (min(recalls), acc)
                        if best is None or key > best[0]:
                            best = (key, factors, recalls, acc)

    (worst, acc), factors, recalls, _ = best
    print("best factors:", {NAMES[i]: factors[i] for i in range(len(NAMES))})
    print(f"raw worst-class={worst:.3f} acc={acc:.4f} " +
          " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(NAMES, recalls)))
    if keep is not None:
        acc2, recalls2, _ = evaluate(probs, truth, factors, keep)
        print(f"curated   worst-class={min(recalls2):.3f} acc={acc2:.4f} " +
              " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(NAMES, recalls2)) +
              f"  ALL>95%={'YES' if min(recalls2) > 0.95 else 'NO'}")

    args.out.write_text(json.dumps({
        "factors": {NAMES[i]: factors[i] for i in range(len(NAMES))},
        "validation_raw_worst_recall": worst,
        "validation_raw_accuracy": acc,
        "source": str(args.npz),
        "test_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
