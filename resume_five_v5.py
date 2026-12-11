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
    parser.add_argument("--checkpoint", type=Path, default=MODELS.parent / "five-v5-models" / "best_accuracy.keras")
    parser.add_argument("--output", type=Path, default=MODELS.parent / "five-v5-models")
    parser.add_argument("--initial-epoch", type=int, default=4)
    parser.add_argument("--best-validation-accuracy", type=float, default=0.4730)
    parser.add_argument("--export-only", action="store_true", help="Evaluate and export the saved best checkpoint without training.")
    args = parser.parse_args()
    train_rows, validation_rows, test_rows = group_splits(args.crop)
    counts = Counter(label for _, label in train_rows)
    model = tf.keras.models.load_model(args.checkpoint, compile=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.01),
        metrics=["accuracy"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            args.output / "best_accuracy.keras",
            monitor="val_accuracy", mode="max", save_best_only=True,
            initial_value_threshold=args.best_validation_accuracy,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            args.output / "last.keras", save_best_only=False,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=4, factor=0.5, min_lr=5e-6,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=12, restore_best_weights=True,
        ),
    ]
    epochs_ran = 0
    if not args.export_only:
        history = model.fit(
            make_dataset(train_rows, True),
            validation_data=make_dataset(validation_rows, False),
            initial_epoch=args.initial_epoch,
            epochs=75,
            callbacks=callbacks,
        )
        epochs_ran = len(history.history["loss"])
    best_path = args.checkpoint if args.export_only else args.output / "best_accuracy.keras"
    best = tf.keras.models.load_model(best_path, compile=False)
    best.compile(
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.01),
        metrics=["accuracy"],
    )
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
        "epochs_ran_in_resume": epochs_ran,
        "starting_epoch": args.initial_epoch,
        "selection_metric": "source-grouped validation accuracy",
        "test_used_for_selection": False,
        "training": "resumed from a from-scratch five-class CNN checkpoint",
    }, indent=2))


if __name__ == "__main__":
    main()
