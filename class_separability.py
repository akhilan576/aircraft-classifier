"""Rank 5-class subsets by how separable their ImageNet feature centroids are."""
import itertools
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
NAMES = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
PER_CLASS = 60
rng = np.random.default_rng(7)

model = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", pooling="avg")


def features(paths):
    out = []
    for start in range(0, len(paths), 32):
        batch = []
        for p in paths[start:start + 32]:
            data = tf.io.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False)
            data.set_shape([None, None, 3])
            batch.append(tf.image.resize(data, (224, 224), antialias=True))
        out.append(model(tf.stack(batch), training=False).numpy())
    return np.concatenate(out)


centroids = {}
for name in NAMES:
    files = sorted((ROOT / name).glob("*"))
    pick = rng.choice(len(files), size=min(PER_CLASS, len(files)), replace=False)
    feats = features([files[i] for i in pick])
    vec = feats.mean(0)
    centroids[name] = vec / np.linalg.norm(vec)
    print(f"{name:8} n={len(pick)}", flush=True)

names = list(centroids)
mat = np.array([[centroids[a] @ centroids[b] for b in names] for a in names])
print("\ncosine similarity (lower = more distinct):")
print("        " + "".join(f"{n:>8}" for n in names))
for i, a in enumerate(names):
    print(f"{a:8}" + "".join(f"{mat[i, j]:8.2f}" for j in range(len(names))))

scored = []
for combo in itertools.combinations(range(len(names)), 5):
    pairs = [mat[i, j] for i, j in itertools.combinations(combo, 2)]
    scored.append((float(np.mean(pairs)), float(np.max(pairs)), combo))
scored.sort()
print("\nbest 5-class subsets (lowest mean pairwise similarity):")
for mean, worst, combo in scored[:10]:
    label = ", ".join(names[i] for i in combo)
    print(f"  mean={mean:.3f} worst={worst:.3f}  {label}")

current = ["B2", "F14", "F16", "F22", "F35"]
idx = [names.index(n) for n in current]
pairs = [mat[i, j] for i, j in itertools.combinations(idx, 2)]
print(f"\ncurrent set mean={np.mean(pairs):.3f} worst={np.max(pairs):.3f}")
print("worst current pair:", max(((mat[i, j], names[i], names[j]) for i, j in itertools.combinations(idx, 2))))
