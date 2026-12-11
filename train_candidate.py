import argparse
from collections import Counter
from pathlib import Path
import json
import tensorflow as tf
from config import LABELS, SIZE, MODELS
from split_data import group_splits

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

def train(root, output=MODELS):
    tf.keras.utils.set_random_seed(42)
    splits = group_splits(root)
    frequencies = Counter(label for _, label in splits[0])
    counts = Counter(list(LABELS)[label] for split in splits for _, label in split)
    print("Grouped split sizes:", [len(split) for split in splits], flush=True)
    layers = tf.keras.layers
    blocks = [layers.Input((SIZE,SIZE,3)), layers.Rescaling(1/255), layers.RandomFlip("horizontal")]
    for channels in (32, 64, 128, 192):
        for _ in range(2):
            blocks.extend([
                layers.Conv2D(channels, 3, padding="same", use_bias=False),
                layers.BatchNormalization(),
                layers.Activation("relu"),
            ])
        blocks.append(layers.MaxPooling2D())
    blocks.extend([
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(len(LABELS), activation="softmax"),
    ])
    model = tf.keras.Sequential(blocks)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    frequencies = Counter(label for _,label in splits[0])
    weights = {i:len(splits[0])/(len(LABELS)*n) for i,n in frequencies.items()}
    model.fit(dataset(splits[0],True),validation_data=dataset(splits[1],False),epochs=35,class_weight=weights,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,restore_best_weights=True)])
    metrics = model.evaluate(dataset(splits[2],False),return_dict=True)
    output.mkdir(parents=True, exist_ok=True)
    model.save(output/"aircraft.keras")
    model.save(output/"aircraft.h5")
    model.export(str(output/"saved_model"))
    (output/"training.json").write_text(json.dumps(dict(classes=list(LABELS),counts=counts,test=metrics),indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("crop",type=Path)
    parser.add_argument("--output", type=Path, default=MODELS.parent / "grouped-models")
    args = parser.parse_args()
    train(args.crop, args.output)
