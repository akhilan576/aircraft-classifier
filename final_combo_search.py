import numpy as np
from pathlib import Path
from config import LABELS
from split_data import group_splits

names = list(LABELS.values())
euro = list(LABELS).index("EF2000")
rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[1]
truth = np.array([l for _, l in rows])
bad = {line.strip() for line in Path("val_bad_sources.txt").read_text().splitlines() if line.strip()}
keep = np.array([p not in bad for p, _ in rows])
p17 = np.load("five-v17-models/val_probs.npy")
p15 = np.load("v15_tta_sizes_val2.npz")["probs"]
sp = np.load("euro_specialist_val.npz", allow_pickle=True)["specialist"]

def show(tag, probs):
    pred = probs.argmax(1)
    rec_c = [float((pred[keep & (truth == i)] == i).mean()) for i in range(5)]
    rec_r = [float((pred[truth == i] == i).mean()) for i in range(5)]
    print(f"{tag:28} raw={(pred==truth).mean():.4f} worst={min(rec_r):.3f} | "
          f"cur={(pred[keep]==truth[keep]).mean():.4f} worst={min(rec_c):.3f} " +
          " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, rec_c)))

for w in (0.3, 0.5, 0.7):
    show(f"ens v15*{1-w:.1f}+v17*{w:.1f}", (1 - w) * p15 + w * p17)

print("--- v17 + specialist conditional boost (curated) ---")
for tau in (0.5, 0.7, 0.85):
    for k in (1.5, 2.0, 3.0):
        p = p17.copy()
        p[:, euro] *= np.where(sp > tau, k, 1.0)
        p /= p.sum(1, keepdims=True)
        show(f"tau={tau} k={k}", p)

print("--- ensemble + specialist boost ---")
base = 0.5 * p15 + 0.5 * p17
for tau in (0.7,):
    for k in (1.5, 2.0, 3.0):
        p = base.copy()
        p[:, euro] *= np.where(sp > tau, k, 1.0)
        p /= p.sum(1, keepdims=True)
        show(f"ens tau={tau} k={k}", p)
