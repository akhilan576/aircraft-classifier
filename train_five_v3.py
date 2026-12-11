import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

from config import LABELS, MODELS, SIZE
from split_data import group_splits
from train_generalized import make_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--base", type=Path, default=MODELS.parent / "five-models" / "aircraft.keras")
    parser.add_argument("--output", type=Path, default=MODELS.parent / "five-v3-models")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(327)
    train_rows, validation_rows, test_rows = group_splits(args.crop)
    counts = Counter(label for _, label in train_rows)
    frequencies = [counts[i] for i in range(len(LABELS))]
    mean = sum(frequencies) / len(frequencies)
    weights = tf.constant([(mean / count) ** 0.5 for count in frequencies], dtype=tf.float32)

    def balanced_loss(y_true, y_pred):
        per_class = -y_true * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)) * weights
        return tf.reduce_sum(per_class, axis=-1)

    model = tf.keras.models.load_model(args.base, compile=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=balanced_loss,
        metrics=["accuracy"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    best_path = args.output / "best_accuracy.keras"
    history = model.fit(
        make_dataset(train_rows, True),
        validation_data=make_dataset(validation_rows, False),
        epochs=30,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-7),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=8, restore_best_weights=True),
        ],
    )
    best = tf.keras.models.load_model(best_path, compile=False)
    best.compile(loss=balanced_loss, metrics=["accuracy"])
    metrics = best.evaluate(make_dataset(validation_rows, False), return_dict=True)
    best.save(args.output / "aircraft.keras")
    best.save(args.output / "aircraft.h5")
    best.export(str(args.output / "saved_model"))
    (args.output / "training.json").write_text(json.dumps({
        "classes": list(LABELS),
        "train_counts": {LABELS[list(LABELS)[i]]: counts[i] for i in range(len(LABELS))},
        "split_sizes": [len(train_rows), len(validation_rows), len(test_rows)],
        "image_size": SIZE,
        "validation_metrics": metrics,
        "epochs_ran": len(history.history["loss"]),
        "selection_metric": "source-grouped validation accuracy",
        "test_used_for_selection": False,
        "training": "fine-tuned CNN originally initialized with random weights",
    }, indent=2))


if __name__ == "__main__":
    main()
