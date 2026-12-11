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
    counts = Counter(list(LABELS)[label] for split in splits for _, label in split)
    print("Grouped split sizes:", [len(split) for split in splits], flush=True)
    layers = tf.keras.layers
    inputs = layers.Input((SIZE, SIZE, 3))
    features = layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    features = layers.RandomFlip("horizontal")(features)
    features = layers.RandomZoom(0.12)(features)
    features = layers.Conv2D(32, 5, strides=2, padding="same", use_bias=False)(features)
    features = layers.BatchNormalization()(features)
    features = layers.Activation("relu")(features)
    for channels in (32, 64, 128, 192):
        features = layers.AveragePooling2D(pool_size=2)(features)
        features = layers.Conv2D(channels, 1, use_bias=False)(features)
        features = layers.BatchNormalization()(features)
        for _ in range(2):
            shortcut = features
            features = layers.Conv2D(channels, 3, padding="same", use_bias=False)(features)
            features = layers.BatchNormalization()(features)
            features = layers.Activation("relu")(features)
            features = layers.Conv2D(channels, 3, padding="same", use_bias=False)(features)
            features = layers.BatchNormalization()(features)
            features = layers.Add()([shortcut, features])
            features = layers.Activation("relu")(features)

    features = layers.Concatenate()([
        layers.GlobalAveragePooling2D()(features),
        layers.GlobalMaxPooling2D()(features),
    ])
    features = layers.Dropout(0.25)(features)
    outputs = layers.Dense(len(LABELS), activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    validation = dataset(splits[1], False)
    model.fit(dataset(splits[0], True), validation_data=validation, epochs=75, callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5),
        tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True),
    ])
    metrics = model.evaluate(validation, return_dict=True)
    output.mkdir(parents=True, exist_ok=True)
    model.save(output/"aircraft.keras")
    model.save(output/"aircraft.h5")
    model.export(str(output/"saved_model"))
    (output/"training.json").write_text(json.dumps(dict(classes=list(LABELS),counts=counts,validation=metrics),indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("crop",type=Path)
    parser.add_argument("--output", type=Path, default=MODELS.parent / "pooled-models")
    args = parser.parse_args()
    train(args.crop, args.output)
