import argparse
import os
from collections import Counter
import json
from pathlib import Path

import tensorflow as tf

from config import LABELS, MODELS, SIZE
from split_data import group_splits


def make_dataset(rows, training):
    paths, labels = zip(*rows)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        ds = ds.shuffle(len(rows), seed=42, reshuffle_each_iteration=True)

    def read(path, label):
        image = tf.io.decode_image(
            tf.io.read_file(path), channels=3, expand_animations=False
        )
        image.set_shape([None, None, 3])
        if os.environ.get("AIRCRAFT_PRESERVE_ASPECT") == "1":
            image = tf.image.resize_with_pad(image, SIZE, SIZE, antialias=True)
        else:
            image = tf.image.resize(image, (SIZE, SIZE), antialias=True)
        return image, tf.one_hot(label, len(LABELS))

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(32).prefetch(tf.data.AUTOTUNE)


def make_model():
    layers = tf.keras.layers
    reg = tf.keras.regularizers.l2(7e-5)
    inputs = layers.Input((SIZE, SIZE, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08, fill_mode="reflect")(x)
    x = layers.RandomZoom(0.16)(x)
    x = layers.RandomTranslation(0.08, 0.08, fill_mode="reflect")(x)
    x = layers.RandomContrast(0.18)(x)
    x = layers.Conv2D(32, 5, strides=2, padding="same", use_bias=False,
                      kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for channels in (32, 64, 128, 192):
        x = layers.AveragePooling2D(pool_size=2)(x)
        x = layers.Conv2D(channels, 1, use_bias=False, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        for _ in range(2):
            skip = x
            y = layers.Conv2D(channels, 3, padding="same", use_bias=False,
                              kernel_regularizer=reg)(x)
            y = layers.BatchNormalization()(y)
            y = layers.Activation("relu")(y)
            y = layers.SpatialDropout2D(0.08)(y)
            y = layers.Conv2D(channels, 3, padding="same", use_bias=False,
                              kernel_regularizer=reg)(y)
            y = layers.BatchNormalization()(y)
            x = layers.Activation("relu")(layers.Add()([skip, y]))
    x = layers.Concatenate()([
        layers.GlobalAveragePooling2D()(x),
        layers.GlobalMaxPooling2D()(x),
    ])
    x = layers.Dropout(0.45)(x)
    outputs = layers.Dense(len(LABELS), activation="softmax",
                           kernel_regularizer=reg)(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--output", type=Path, default=MODELS.parent / "generalized-models")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(73)
    train_rows, validation_rows, _ = group_splits(args.crop)
    train_counts = Counter(LABELS[list(LABELS)[label]] for _, label in train_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    best_path = args.output / "best_accuracy.keras"
    model = make_model()
    history = model.fit(
        make_dataset(train_rows, True),
        validation_data=make_dataset(validation_rows, False),
        epochs=90,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                best_path, monitor="val_accuracy", mode="max", save_best_only=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", patience=4, factor=0.5, min_lr=5e-6
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=12,
                restore_best_weights=True,
            ),
        ],
    )
    best = tf.keras.models.load_model(best_path, compile=False)
    best.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
        metrics=["accuracy"],
    )
    metrics = best.evaluate(make_dataset(validation_rows, False), return_dict=True)
    best.save(args.output / "aircraft.keras")
    best.save(args.output / "aircraft.h5")
    best.export(str(args.output / "saved_model"))
    (args.output / "training.json").write_text(json.dumps({
        "classes": list(LABELS),
        "counts": dict(train_counts),
        "split_sizes": [len(train_rows), len(validation_rows)],
        "validation_best_accuracy": metrics,
        "epochs_ran": len(history.history["loss"]),
        "selection_metric": "source-grouped validation accuracy",
    }, indent=2))


if __name__ == "__main__":
    main()
