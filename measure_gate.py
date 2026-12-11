import numpy as np
import tensorflow as tf
from PIL import Image
from pathlib import Path

from split_data import group_splits

root = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
rows = group_splits(root)[1][::8]
images = []
for p, _ in rows:
    with Image.open(p) as im:
        images.append(np.asarray(im.convert("RGB")))
batch = tf.stack([tf.image.resize_with_pad(tf.constant(im), 224, 224, antialias=True) for im in images])
model = tf.keras.applications.MobileNetV2(weights="imagenet")
scores = model(tf.keras.applications.mobilenet_v2.preprocess_input(batch), training=False).numpy()
aircraft = scores[:, [404, 895, 908]].sum(1)
mx = scores.max(1)
print("n", len(aircraft))
print("aircraft-sum percentiles", {q: round(float(np.percentile(aircraft, q)), 3) for q in (1, 5, 10, 25, 50, 90)})
print("share aircraft-sum <0.02:", round(float((aircraft < 0.02).mean()), 3))
print("share aircraft-sum <0.05:", round(float((aircraft < 0.05).mean()), 3))
print("current gate rejections (sum<0.05 & max>=0.85):", int(((aircraft < 0.05) & (mx >= 0.85)).sum()))
for th in (0.005, 0.01, 0.02):
    print(f"sum<{th} would reject {int((aircraft < th).sum())}/{len(aircraft)} real aircraft crops")
