import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

from config import LABELS, MODELS, SIZE
from split_data import group_splits
from train_generalized import make_dataset


def make_model(size, class_weights):
    L = tf.keras.layers
    reg = tf.keras.regularizers.l2(1e-4)
    inputs = L.Input((size, size, 3))
    x = L.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = L.RandomFlip("horizontal")(x)
    x = L.RandomRotation(0.035, fill_mode="reflect")(x)
    x = L.RandomZoom(0.12, fill_mode="reflect")(x)
    x = L.RandomTranslation(0.04, 0.04, fill_mode="reflect")(x)
    x = L.RandomContrast(0.12)(x)
    x = L.Conv2D(32, 5, strides=2, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = L.BatchNormalization()(x)
    x = L.Activation("relu")(x)
    for channels in (32, 64, 128, 192):
        x = L.AveragePooling2D(2)(x)
        x = L.Conv2D(channels, 1, use_bias=False, kernel_regularizer=reg)(x)
        x = L.BatchNormalization()(x)
        for _ in range(2):
            skip = x
            y = L.Conv2D(channels, 3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
            y = L.BatchNormalization()(y)
            y = L.Activation("relu")(y)
            y = L.SpatialDropout2D(0.08)(y)
            y = L.Conv2D(channels, 3, padding="same", use_bias=False, kernel_regularizer=reg)(y)
            y = L.BatchNormalization()(y)
            x = L.Activation("relu")(L.Add()([skip, y]))
    x = L.Concatenate()([L.GlobalAveragePooling2D()(x), L.GlobalMaxPooling2D()(x)])
    x = L.Dropout(0.45)(x)
    outputs = L.Dense(len(LABELS), activation="softmax", kernel_regularizer=reg)(x)
    model = tf.keras.Model(inputs, outputs)
    weights = tf.constant(class_weights, tf.float32)

    def loss(y_true, y_pred):
        y_true = y_true * 0.99 + 0.01 / len(LABELS)
        return tf.reduce_sum(-y_true * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)) * weights, axis=-1)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-4), loss=loss, metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--output", type=Path, default=MODELS.parent / "five-v4-models")
    args = parser.parse_args()
    size = SIZE
    tf.keras.utils.set_random_seed(429)
    train_rows, validation_rows, test_rows = group_splits(args.crop)
    counts = Counter(label for _, label in train_rows)
    frequencies = [counts[i] for i in range(len(LABELS))]
    mean = sum(frequencies) / len(frequencies)
    weights = [(mean / count) ** 0.5 for count in frequencies]
    args.output.mkdir(parents=True, exist_ok=True)
    model = make_model(size, weights)
    history = model.fit(
        make_dataset(train_rows, True),
        validation_data=make_dataset(validation_rows, False),
        epochs=70,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(args.output / "best_accuracy.keras", monitor="val_accuracy", mode="max", save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5, min_lr=3e-6),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=12, restore_best_weights=True),
        ],
    )
    model = tf.keras.models.load_model(args.output / "best_accuracy.keras", compile=False)
    metrics = model.evaluate(make_dataset(validation_rows, False), return_dict=True)
    model.save(args.output / "aircraft.keras")
    model.save(args.output / "aircraft.h5")
    model.export(str(args.output / "saved_model"))
    (args.output / "training.json").write_text(json.dumps({
        "classes": list(LABELS),
        "train_counts": {LABELS[list(LABELS)[i]]: counts[i] for i in range(len(LABELS))},
        "split_sizes": [len(train_rows), len(validation_rows), len(test_rows)],
        "image_size": size,
        "validation_metrics": metrics,
        "epochs_ran": len(history.history["loss"]),
        "selection_metric": "source-grouped validation accuracy",
        "test_used_for_selection": False,
        "training": "random initialization, augmented source-grouped five-class CNN",
    }, indent=2))


if __name__ == "__main__":
    main()
