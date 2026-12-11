import re
import random
from collections import Counter
from pathlib import Path

import requests

from config import LABELS
from split_data import group_splits

root = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
rows = group_splits(root)[1]
by = {}
for p, l in rows:
    by.setdefault(l, []).append(p)
names = list(LABELS.values())
sel = []
for l, ps in by.items():
    sel += [(p, l) for p in ps[:20]]
random.Random(2).shuffle(sel)

s = requests.Session()
s.trust_env = False
res = Counter()
for p, l in sel:
    try:
        with open(p, "rb") as f:
            r = s.post("http://127.0.0.1:5000/", files={"photo": (Path(p).name, f)}, timeout=60)
        m = re.search(r'data-prediction="([^"]+)"', r.text)
        pred = m.group(1) if m else "failed"
    except Exception:
        pred = "failed"
    if pred in ("uncertain", "unrelated", "failed"):
        res[l, pred] += 1
    else:
        res[l, "correct" if pred == list(LABELS)[l] else "wrong"] += 1

print("Class                    Correct Wrong Unc Rej Fail")
for l in range(len(names)):
    print(f"{names[l]:24}", *(f"{res[l, o]:8}" for o in ("correct", "wrong", "uncertain", "unrelated", "failed")))
c = sum(res[l, "correct"] for l in range(len(names)))
print(f"Live site accuracy: {c}/{len(sel)} ({c / len(sel):.1%})")
