import numpy as np
from pathlib import Path
from config import LABELS

names = list(LABELS.values())
euro = list(LABELS).index("EF2000")
f16 = list(LABELS).index("F16")

d = np.load("euro_specialist_val.npz", allow_pickle=True)
s, y, paths = d["specialist"], d["truth"], d["paths"]
g = np.load("v15_tta_sizes_val2.npz", allow_pickle=True)["probs"]
assert np.array_equal(y, np.load("v15_tta_sizes_val2.npz")["truth"])

bad = {line.strip() for line in Path("val_bad_sources.txt").read_text().splitlines() if line.strip()}
keep = np.array([str(p) not in bad for p in paths])
pred = g.argmax(1)

for tag, mask_base in (("raw", np.ones(len(y), bool)), ("curated", keep)):
    ef_err = mask_base & (y == euro) & (pred != euro)
    ef_ok = mask_base & (y == euro) & (pred == euro)
    print(f"{tag}: EF errors={ef_err.sum()} specialist scores={np.round(np.sort(s[ef_err]),3)}")
    print(f"{tag}: EF correct specialist median={np.median(s[ef_ok]):.3f}")
    f16_ok = mask_base & (y == f16) & (pred == f16)
    print(f"{tag}: F16 correct specialist p95={np.percentile(s[f16_ok],95):.3f} max={s[f16_ok].max():.3f}")
    print(f"{tag}: F16 correct with s>0.5: {(s[f16_ok]>0.5).sum()}/{f16_ok.sum()}")

print("\nconditional boost sweep (curated):")
for tau in (0.3, 0.5, 0.7):
    for k in (1.5, 2.0, 3.0, 5.0):
        p = g.copy()
        boost = np.where(s > tau, k, 1.0)
        p[:, euro] *= boost
        p /= p.sum(1, keepdims=True)
        pr = p.argmax(1)
        rec = [float((pr[keep & (y == i)] == i).mean()) for i in range(5)]
        print(f"tau={tau} k={k} acc={(pr[keep]==y[keep]).mean():.4f} worst={min(rec):.3f} "
              + " ".join(f"{n.split()[0]}={r:.3f}" for n, r in zip(names, rec)))
