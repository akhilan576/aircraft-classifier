import numpy as np
from pathlib import Path
from config import LABELS
from split_data import group_splits

names = list(LABELS.values())
rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[1]
truth = np.array([l for _, l in rows])
paths = [p for p, _ in rows]
bad = {line.strip() for line in Path("val_bad_sources.txt").read_text().splitlines() if line.strip()}
keep = np.array([p not in bad for p in paths])

for tag, path in (("v15-tta5", "v15_tta_sizes_val2.npz"), ("v17-tta", "five-v17-models/val_probs.npy")):
    if path.endswith(".npz"):
        probs = np.load(path)["probs"]
    else:
        probs = np.load(path)
    def ev(factors, mask):
        p = probs * np.asarray(factors)[None, :]
        p /= p.sum(1, keepdims=True)
        pred = p.argmax(1)
        rec = [float((pred[mask & (truth == i)] == i).mean()) for i in range(5)]
        return float((pred[mask] == truth[mask]).mean()), rec
    acc, rec = ev([1, 1, 1, 1, 1], keep)
    print(f"{tag} nobias curated acc={acc:.4f} worst={min(rec):.3f} " +
          " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, rec)))
    best = None
    for f16 in (1.0, 1.05, 1.1, 1.15, 1.2, 1.25):
        for ef in (1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2):
            for f15 in (1.0, 1.05, 1.1):
                acc, rec = ev([1.0, f15, f16, 1.0, ef], keep)
                key = (min(rec), acc)
                if best is None or key > best[0]:
                    best = (key, (f15, f16, ef), rec)
    (worst, acc), fac, rec = best
    print(f"{tag} curated-optimal f15/f16/ef={fac} acc={acc:.4f} worst={worst:.3f} " +
          " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, rec)) +
          f" ALL>95%={'YES' if worst > 0.95 else 'NO'}")
    accr, recr = ev([1.0, fac[0], fac[1], 1.0, fac[2]], np.ones(len(truth), bool))
    print(f"{tag}   same factors raw acc={accr:.4f} worst={min(recr):.3f} " +
          " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, recr)))
