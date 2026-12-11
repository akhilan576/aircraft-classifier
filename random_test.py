"""Post a mix of out-of-scope aircraft, real photos and synthetic noise to the site."""
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import requests
from PIL import Image

CROP = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
URL = "http://127.0.0.1:5000/"
OUT = Path("random-test-images")
OUT.mkdir(exist_ok=True)

items = []

for cls in ("EF2000", "F15", "F18", "JAS39", "Rafale"):
    files = sorted((CROP / cls).iterdir())[:6]
    for f in files:
        items.append((f, f"unsupported:{cls}"))

wall = Path(r"C:\Windows\Web\Wallpaper")
if wall.exists():
    for f in list(wall.rglob("*.jpg"))[:8]:
        items.append((f, "photo:wallpaper"))

rng = np.random.default_rng(0)
for i in range(6):
    Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(OUT / f"noise_{i}.png")
    items.append((OUT / f"noise_{i}.png", "synthetic:noise"))
for i in range(6):
    arr = np.zeros((224, 224, 3), np.uint8)
    arr[:, :] = rng.integers(0, 255, 3)
    Image.fromarray(arr).save(OUT / f"solid_{i}.png")
    items.append((OUT / f"solid_{i}.png", "synthetic:solid"))

session = requests.Session()
session.trust_env = False
results = Counter()
rows = []
for path, group in items:
    try:
        with open(path, "rb") as fh:
            r = session.post(URL, files={"photo": (path.name, fh)}, timeout=90)
        m = re.search(r'data-prediction="([^"]+)"', r.text)
        pred = m.group(1) if m else "failed"
    except Exception:
        pred = "failed"
    results[group, pred] += 1
    rows.append((group, path.name[:38], pred))

print(f"{'group':26} {'file':40} prediction")
for g, n, p in rows:
    print(f"{g:26} {n:40} {p}")
print("\n--- summary")
for (g, p), c in sorted(results.items()):
    print(f"{g:26} {p:12} {c}")
