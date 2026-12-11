"""Five-class transfer-learning trainer (v8).

Phase A: frozen ImageNet backbone, train head only.
Phase B: unfreeze top layers (BN stays frozen), low-LR fine-tune.
Selection: source-grouped validation accuracy. Test split never loaded.
Input is raw 0-255 float; backbones below include their own preprocessing,
so the exported model plugs straight into app.py with SIZE=224.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

LABELS = {"B2": "B-2 Spirit", "F14": "F-14 Tomcat", "F16": "F-16 Fighting Falcon",
          "F22": "F-22 Raptor", "F35": "F-35 Lightning II"}
BACKBONES = {
    "efficientnetv2b0": (tf.keras.applications.EfficientNetV2B0, 224),
    "efficientnetv2s": (tf.keras.applications.EfficientNetV2S, 384),
    "convnext_tiny": (tf.keras.applications.ConvNeXtTiny, 224),
    "convnext_small": (tf.keras.applications.ConvNeXtSmall, 224),
    "mobilenetv3": (tf.keras.applications.MobileNetV3Large, 224),
}


def make_dataset(rows, training, size, class_weights):
    paths, labels = zip(*rows)
    weights = [class_weights[l] for l in labels]
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels), weights))
    if training:
        ds = ds.shuffle(len(rows), seed=42, reshuffle_each_iteration=True)

    def read(path, label, weight):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (size, size), antialias=True)
        return image, tf.one_hot(label, len(LABELS)), weight

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(32).prefetch(tf.data.AUTOTUNE)


def build_model(backbone_name, size):
    factory, _ = BACKBONES[backbone_name]
    backbone = factory(include_top=False, weights="imagenet", pooling="avg")
    backbone.trainable = False
    layers = tf.keras.layers
    inputs = layers.Input((size, size, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08, fill_mode="reflect")(x)
    x = layers.RandomZoom(0.15, fill_mode="reflect")(x)
    x = layers.RandomTranslation(0.08, 0.08, fill_mode="reflect")(x)
    x = layers.RandomContrast(0.15)(x)
    x = backbone(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(LABELS), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), backbone


def set_fine_tune(backbone, unfreeze_last):
    backbone.trainable = True
    layers = backbone.layers
    cutoff = max(0, len(layers) - unfreeze_last)
    for i, layer in enumerate(layers):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        elif i < cutoff:
            layer.trainable = False
        else:
            layer.trainable = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "five-v8-models")
    parser.add_argument("--backbone", choices=list(BACKBONES), default="efficientnetv2b0")
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--ft-epochs", type=int, default=45)
    parser.add_argument("--ft-lr", type=float, default=2e-5)
    parser.add_argument("--unfreeze-last", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from split_data import group_splits

    size = args.size or BACKBONES[args.backbone][1]
    tf.keras.utils.set_random_seed(args.seed)
    train_rows, validation_rows, test_rows = group_splits(args.crop)
    counts = Counter(label for _, label in train_rows)
    freqs = [counts[i] for i in range(len(LABELS))]
    mean = sum(freqs) / len(freqs)
    class_weights = [(mean / c) ** 0.5 for c in freqs]
    print(f"backbone={args.backbone} size={size} train={len(train_rows)} val={len(validation_rows)} test_reserved={len(test_rows)}", flush=True)
    print("class_weights(sqr-inv):", [round(w, 3) for w in class_weights], flush=True)

    train_ds = make_dataset(train_rows, True, size, class_weights)
    val_ds = make_dataset(validation_rows, False, size, class_weights)
    steps = len(train_rows) // 32

    args.output.mkdir(parents=True, exist_ok=True)
    best_path = args.output / "best_accuracy.keras"
    model, backbone = build_model(args.backbone, size)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    print("== Phase A: frozen backbone, head only ==", flush=True)
    hist_a = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, verbose=2,
                       callbacks=[tf.keras.callbacks.CSVLogger(str(args.output / "history.csv"), append=False)])
    print(f"Phase A best val_accuracy: {max(hist_a.history['val_accuracy']):.4f}", flush=True)
    model.save(args.output / "phaseA_head.keras")

    set_fine_tune(backbone, args.unfreeze_last)
    n_trainable = sum(int(tf.size(v)) for v in model.trainable_variables)
    print(f"== Phase B: fine-tune top {args.unfreeze_last} layers, trainable params={n_trainable} ==", flush=True)
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(args.ft_lr, decay_steps=args.ft_epochs * steps)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(args.output / "history.csv"), append=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=12, restore_best_weights=True),
    ]
    hist_b = model.fit(train_ds, validation_data=val_ds, epochs=args.ft_epochs, verbose=2, callbacks=callbacks)

    best = tf.keras.models.load_model(best_path, compile=False)
    best.compile(loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05), metrics=["accuracy"])
    metrics = best.evaluate(val_ds, return_dict=True)
    print(f"FINAL val metrics: {metrics}", flush=True)
    best.save(args.output / "aircraft.keras")
    best.save(args.output / "aircraft.h5")
    best.export(str(args.output / "saved_model"))
    (args.output / "training.json").write_text(json.dumps({
        "classes": list(LABELS), "backbone": args.backbone, "image_size": size,
        "train_counts": {LABELS[list(LABELS)[i]]: counts[i] for i in range(len(LABELS))},
        "split_sizes": [len(train_rows), len(validation_rows), len(test_rows)],
        "validation_metrics": {k: float(v) for k, v in metrics.items()},
        "phaseA_best_val_accuracy": max(hist_a.history["val_accuracy"]),
        "phaseB_epochs_ran": len(hist_b.history["loss"]),
        "selection_metric": "source-grouped validation accuracy",
        "test_used_for_selection": False,
        "training": "ImageNet transfer learning, two-phase, sqrt-inverse class weights",
    }, indent=2))


if __name__ == "__main__":
    main()
