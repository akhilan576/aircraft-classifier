import argparse
from collections import Counter
from pathlib import Path
import json
import random
import tensorflow as tf
from config import LABELS, SIZE, MODELS

def dataset(rows, training):
    paths, labels = zip(*rows)
    data = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        data = data.shuffle(len(rows), seed=42)
    def read(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (SIZE, SIZE), antialias=True), label
    return data.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)

def train(root):
    tf.keras.utils.set_random_seed(42)
    splits = [[], [], []]
    counts = {}
    for i, label in enumerate(LABELS):
        files = sorted(str(p) for p in (root / label).glob("*") if p.suffix.lower() in {".jpg",".jpeg",".png"})
        counts[label] = len(files)
        if len(files) < 10:
            raise ValueError(f"{label}: found {len(files)} photos under {root / label}; check the crop directory.")
        random.Random(42).shuffle(files)
        n = max(1, len(files)//10)
        for split, paths in zip(splits, [files[2*n:], files[:n], files[n:2*n]]):
            split.extend((path, i) for path in paths)
    print("Available cropped images per class:", counts, flush=True)
    layers = tf.keras.layers
    blocks = [layers.Input((SIZE,SIZE,3)), layers.Rescaling(1/255), layers.RandomFlip("horizontal")]
    for channels in (32,64,128):
        blocks.extend([layers.Conv2D(channels,3,padding="same",activation="relu"),layers.MaxPooling2D()])
    blocks.extend([layers.GlobalAveragePooling2D(),layers.Dropout(.25),layers.Dense(len(LABELS),activation="softmax")])
    model = tf.keras.Sequential(blocks)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    frequencies = Counter(label for _,label in splits[0])
    weights = {i:len(splits[0])/(len(LABELS)*n) for i,n in frequencies.items()}
    model.fit(dataset(splits[0],True),validation_data=dataset(splits[1],False),epochs=35,class_weight=weights,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,restore_best_weights=True)])
    metrics = model.evaluate(dataset(splits[2],False),return_dict=True)
    MODELS.mkdir(exist_ok=True)
    model.save(MODELS/"aircraft.keras")
    model.save(MODELS/"aircraft.h5")
    model.export(str(MODELS/"saved_model"))
    (MODELS/"training.json").write_text(json.dumps(dict(classes=list(LABELS),counts=counts,test=metrics),indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("crop",type=Path)
    train(parser.parse_args().crop)
