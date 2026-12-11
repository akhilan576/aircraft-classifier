"""Split validation accuracy by whether the row's source photo has consistent labels."""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import ALL_LABELS, LABELS
from split_data import group_splits

PAT = re.compile(r"([a-f0-9]{32})_\d+", re.IGNORECASE)
root = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"

groups = defaultdict(set)
for key in ALL_LABELS:
    for p in (root / key).iterdir():
        m = PAT.fullmatch(p.stem)
        if m:
            groups[m.group(1)].add(key)
conflict = {g for g, c in groups.items() if len(c) > 1}

rows = group_splits(root)[1]
model = tf.keras.models.load_model("five-v8-models/best_accuracy.keras", compile=False)
size = model.input_shape[1]

paths = [p for p, _ in rows]
truth = np.array([t for _, t in rows])
ds = tf.data.Dataset.from_tensor_slices(paths)


def read(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    return tf.image.resize(img, (size, size), antialias=True)


ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
probs = []
for batch in ds:
    out = model(tf.concat([batch, tf.image.flip_left_right(batch)], axis=0), training=False).numpy()
    p = (out[: len(batch)] + out[len(batch):]) / 2
    probs.append(p)
pred = np.concatenate(probs).argmax(1)
ok = pred == truth

is_conf = np.array([PAT.fullmatch(Path(p).stem).group(1) in conflict for p in paths])
print(f"validation rows: {len(rows)}")
print(f"  clean-label rows: {int((~is_conf).sum())}  acc={ok[~is_conf].mean():.1%}")
print(f"  conflicting rows: {int(is_conf.sum())}  acc={ok[is_conf].mean():.1%}")
print(f"  overall: {ok.mean():.1%}")
for i, name in enumerate(LABELS.values()):
    m = truth == i
    print(f"{name:24} clean {ok[m & ~is_conf].mean() if (m & ~is_conf).any() else float('nan'):.1%} "
          f"({int((m & ~is_conf).sum())})  conflict {ok[m & is_conf].mean() if (m & is_conf).any() else float('nan'):.1%} "
          f"({int((m & is_conf).sum())})")
