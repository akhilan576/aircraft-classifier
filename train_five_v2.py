import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

from config import LABELS, MODELS, SIZE
from split_data import group_splits


def datasets(rows, size, training):
    paths, labels = zip(*rows)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        ds = ds.shuffle(len(rows), seed=214, reshuffle_each_iteration=True)

    def read(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (size, size), antialias=True)
        return image, tf.one_hot(label, len(LABELS))

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.batch(32, drop_remainder=True)

        def mixup(images, labels):
            amount = tf.random.uniform([], 0.12, 0.35)
            order = tf.random.shuffle(tf.range(tf.shape(images)[0]))
            mixed_images = amount * images + (1.0 - amount) * tf.gather(images, order)
            mixed_labels = amount * labels + (1.0 - amount) * tf.gather(labels, order)
            return mixed_images, mixed_labels

        ds = ds.map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(32)
    return ds.prefetch(tf.data.AUTOTUNE)


def make_model(size, class_weights):
    layers = tf.keras.layers
    inputs = layers.Input((size, size, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.055, fill_mode="reflect")(x)
    x = layers.RandomZoom(0.18, fill_mode="reflect")(x)
    x = layers.RandomTranslation(0.07, 0.07, fill_mode="reflect")(x)
    x = layers.RandomContrast(0.16)(x)
    x = layers.Conv2D(32, 5, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for channels in (32, 64, 128, 160):
        x = layers.AveragePooling2D(2)(x)
        x = layers.Conv2D(channels, 1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        for block in range(2):
            skip = x
            y = layers.Conv2D(channels, 3, padding="same", use_bias=False)(x)
            y = layers.BatchNormalization()(y)
            y = layers.Activation("relu")(y)
            y = layers.SpatialDropout2D(0.10)(y)
            y = layers.Conv2D(channels, 3, padding="same", use_bias=False)(y)
            y = layers.BatchNormalization()(y)
            x = layers.Activation("relu")(layers.Add()([skip, y]))
    x = layers.Concatenate()([
        layers.GlobalAveragePooling2D()(x),
        layers.GlobalMaxPooling2D()(x),
    ])
    x = layers.Dropout(0.42)(x)
    outputs = layers.Dense(len(LABELS), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    weights = tf.constant(class_weights, dtype=tf.float32)

    def balanced_loss(y_true, y_pred):
        y_true = y_true * 0.98 + 0.02 / len(LABELS)
        per_class = -y_true * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)) * weights
        return tf.reduce_sum(per_class, axis=-1)

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=2e-4, weight_decay=2e-5),
        loss=balanced_loss,
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--output", type=Path, default=MODELS.parent / "five-v2-models")
    args = parser.parse_args()
    size = SIZE
    tf.keras.utils.set_random_seed(214)
    train_rows, validation_rows, test_rows = group_splits(args.crop)
    counts = Counter(label for _, label in train_rows)
    frequencies = [counts[i] for i in range(len(LABELS))]
    mean = sum(frequencies) / len(frequencies)
    weights = [(mean / count) ** 0.5 for count in frequencies]
    args.output.mkdir(parents=True, exist_ok=True)
    model = make_model(size, weights)
    best_path = args.output / "best_accuracy.keras"
    history = model.fit(
        datasets(train_rows, size, True),
        validation_data=datasets(validation_rows, size, False),
        epochs=70,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5, min_lr=3e-6),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=13, restore_best_weights=True),
        ],
    )
    best = tf.keras.models.load_model(best_path, compile=False)
    metrics = best.evaluate(datasets(validation_rows, size, False), return_dict=True)
    best.save(args.output / "aircraft.keras")
    best.save(args.output / "aircraft.h5")
    best.export(str(args.output / "saved_model"))
    (args.output / "training.json").write_text(json.dumps({
        "classes": list(LABELS),
        "train_counts": {LABELS[list(LABELS)[i]]: counts[i] for i in range(len(LABELS))},
        "split_sizes": [len(train_rows), len(validation_rows), len(test_rows)],
        "image_size": size,
        "validation_metrics": metrics,
        "epochs_ran": len(history.history["loss"]),
        "validation_used_for_selection": True,
        "test_used_for_selection": False,
        "training": "random initialization, class-balanced mixup CNN",
    }, indent=2))


if __name__ == "__main__":
    main()
