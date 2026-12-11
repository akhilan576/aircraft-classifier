import numpy as np
from pathlib import Path
from config import LABELS

names = list(LABELS.values())
d = np.load("v17_test_probs.npz", allow_pickle=True)
probs, truth, paths = d["probs"], d["truth"], d["paths"]
bad = {l.strip() for l in Path("test_bad_sources.txt").read_text().splitlines() if l.strip()}
keep = np.array([str(p) not in bad for p in paths])
print(f"test n={len(truth)} curated n={int(keep.sum())}")


def show(tag, factors):
    p = probs * np.asarray(factors, dtype=float)[None, :]
    p /= p.sum(1, keepdims=True)
    pred = p.argmax(1)
    for label, mask in (("raw", np.ones(len(truth), bool)), ("cur", keep)):
        rec = [float((pred[mask & (truth == i)] == i).mean()) for i in range(5)]
        print(f"{tag:22} {label} acc={(pred[mask]==truth[mask]).mean():.4f} worst={min(rec):.3f} " +
              " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, rec)) +
              f" ALL>95%={'YES' if min(rec) > 0.95 else 'NO'}")


show("nobias", [1, 1, 1, 1, 1])
show("val-raw-optimal bias", [1.0, 1.0, 1.1, 1.0, 2.0])
show("val-cur-optimal bias", [1.0, 1.1, 1.05, 1.0, 1.2])
