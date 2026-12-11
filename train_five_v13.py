# trainer -- this file started life as "v13" and kept getting reused for
# v15/v16/v17 runs (init from a checkpoint, fine-tune, save best). messy but
# it works; the --flags at the bottom control what each run actually does.
# older runs plateaued ~82% because only top layers were unfrozen. full
# fine-tune at a sane LR got us to ~91-92%. BN layers stay frozen, it
# destabilises training otherwise (tried it, regretted it).
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import LABELS
from split_data import group_splits
from train_five_v8 import build_model, set_fine_tune


def make_dataset(rows, training, size, cache=True, class_weights=None):
    paths = [p for p, _ in rows]
    labels = [l for _, l in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    weight_table = tf.constant(class_weights, dtype=tf.float32) if class_weights else None

    def read(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (size, size), antialias=True)
        return tf.cast(image, tf.uint8), label

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()   # resized images in RAM -- decoding every epoch was painfully slow
    if training:
        ds = ds.shuffle(len(rows), seed=42, reshuffle_each_iteration=True)
    ds = ds.batch(32)

    def prepare(images, labels_batch):
        images = tf.cast(images, tf.float32)
        if training:
            images = tf.image.random_brightness(images, 0.10 * 255)
        encoded = tf.one_hot(labels_batch, len(LABELS))
        if weight_table is None:
            return images, encoded
        return images, encoded, tf.gather(weight_table, labels_batch)

    return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def copy_weights(source, target, skip_softmax=False):
    # match by name first. then by position -- keras renames layers in the
    # same process (dense, dense_1, dense_2...) so a resized model built
    # second silently got a random head. wasted an evening on that bug.
    by_name = {layer.name: layer for layer in target.layers}
    target_weighted = [layer for layer in target.layers if layer.get_weights()]
    source_weighted = [layer for layer in source.layers if layer.get_weights()]
    by_position = {}
    if len(target_weighted) == len(source_weighted):
        by_position = {id(s): t for s, t in zip(source_weighted, target_weighted)}
    copied = 0
    for layer in source.layers:
        match = by_name.get(layer.name) or by_position.get(id(layer))
        if match is None or not layer.get_weights():
            continue
        if skip_softmax and getattr(getattr(layer, "activation", None), "__name__", "") == "softmax":
            continue
        weights = layer.get_weights()
        if all(a.shape == b.shape for a, b in zip(weights, match.get_weights())):
            match.set_weights(weights)
            copied += 1
    return copied


def predict(model_for, rows, sizes, batch=32):
    paths = np.array([p for p, _ in rows])
    labels = np.array([l for _, l in rows])
    total = np.zeros((len(rows), len(LABELS)), dtype=np.float64)
    for size in sizes:
        model = model_for(size)
        ds = tf.data.Dataset.from_tensor_slices(list(paths))

        def load(path):
            image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            return tf.image.resize(image, (size, size), antialias=True)

        ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
        probs = []
        for chunk in ds:
            stacked = tf.concat([chunk, tf.image.flip_left_right(chunk)], axis=0)
            p = model(stacked, training=False).numpy()
            probs.append((p[: len(chunk)] + p[len(chunk):]) / 2)
        total += np.concatenate(probs)
    probs = total / len(sizes)
    pred = probs.argmax(1)
    return float((pred == labels).mean()), pred, labels, probs


def report(pred, labels):
    names = list(LABELS.values())
    n = len(names)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    print("confusion (rows=true, cols=pred):", flush=True)
    print("".join(f"{name[:10]:>12}" for name in names))
    for i, name in enumerate(names):
        print(f"{name[:12]:12}" + "".join(f"{v:12d}" for v in cm[i]), flush=True)
    print("per-class recall:", {names[i]: round(cm[i, i] / cm[i].sum(), 3) for i in range(n)}, flush=True)


class MinClassRecall(tf.keras.callbacks.Callback):
    """Log worst per-class validation recall so checkpointing targets the 95% gate."""

    def __init__(self, rows, size, batch=64):
        super().__init__()
        self.paths = [p for p, _ in rows]
        self.truth = np.array([label for _, label in rows])
        self.size = size
        self.batch = batch

    def on_epoch_end(self, epoch, logs=None):
        ds = tf.data.Dataset.from_tensor_slices(self.paths)

        def load(path):
            image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            return tf.image.resize(image, (self.size, self.size), antialias=True)

        ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(self.batch)
        preds = [tf.argmax(self.model(batch, training=False), axis=1).numpy() for batch in ds]
        pred = np.concatenate(preds)
        recalls = []
        for index in range(len(LABELS)):
            mask = self.truth == index
            recalls.append(float((pred[mask] == index).mean()) if mask.any() else 0.0)
        logs = logs if logs is not None else {}
        logs["val_min_recall"] = min(recalls)
        logs["val_macro_recall"] = sum(recalls) / len(recalls)
        print(f" - val_min_recall: {min(recalls):.4f} per-class={[round(r, 3) for r in recalls]}",
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "five-v13-models")
    parser.add_argument("--init", type=Path,
                        default=Path(__file__).parent / "five-v11-models" / "best_accuracy.keras")
    parser.add_argument("--backbone", default="efficientnetv2b0")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--head-epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--skip-head", action="store_true",
                        help="do not copy the source softmax head (use when the class list changed)")
    parser.add_argument("--monitor-min-recall", action="store_true",
                        help="select checkpoints by worst per-class validation recall instead of overall accuracy")
    parser.add_argument("--exclude", type=Path, default=None,
                        help="text file of training image paths to drop (validation split stays unchanged)")
    parser.add_argument("--class-weight-power", type=float, default=0.0)
    parser.add_argument("--unfreeze-bn", action="store_true")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--tta-sizes", type=int, nargs="+", default=[288, 320, 352])
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    train_rows, validation_rows, test_rows = group_splits(args.crop)
    if args.exclude and args.exclude.exists():
        drop = {line.strip() for line in args.exclude.read_text(encoding="utf-8").splitlines()
                if line.strip()}
        before = len(train_rows)
        train_rows = [row for row in train_rows if row[0] not in drop]
        print(f"excluded {before - len(train_rows)} training rows via {args.exclude}", flush=True)
    counts = Counter(label for _, label in train_rows)
    freqs = [counts[i] for i in range(len(LABELS))]
    mean = sum(freqs) / len(freqs)
    class_weights = [(mean / c) ** args.class_weight_power for c in freqs]
    print(f"size={args.size} train={len(train_rows)} val={len(validation_rows)} "
          f"test_reserved={len(test_rows)} class_weights={[round(w, 3) for w in class_weights]}", flush=True)

    train_ds = make_dataset(train_rows, True, args.size,
                            class_weights=class_weights if args.class_weight_power > 0 else None)
    val_ds = make_dataset(validation_rows, False, args.size)
    args.output.mkdir(parents=True, exist_ok=True)

    model, backbone = build_model(args.backbone, args.size)
    init_loaded = bool(args.init and args.init.exists())
    if init_loaded:
        source = tf.keras.models.load_model(args.init, compile=False)
        copied = copy_weights(source, model, skip_softmax=args.skip_head)
        print(f"copied {copied} layers from {args.init}", flush=True)

    # phase A only needed for a fresh head; fine-tune runs from a checkpoint skip it
    if args.head_epochs > 0 and (not init_loaded or args.skip_head):
        backbone.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(args.head_lr),
                      loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
                      metrics=["accuracy"])
        print(f"== Phase A: frozen backbone, {args.head_epochs} head epochs ==", flush=True)
        h = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, verbose=2,
                      callbacks=[tf.keras.callbacks.CSVLogger(str(args.output / "history.csv"), append=False)])
        print(f"Phase A best val_accuracy: {max(h.history['val_accuracy']):.4f}", flush=True)
        model.save(args.output / "phaseA_head.keras")

    # phase B: unfreeze everything except BN, cosine LR. checkpoint saved
    # is by val_accuracy, or by worst-class recall if --monitor-min-recall
    # (that flag exists because overall acc hid the Eurofighter problem)
    set_fine_tune(backbone, 10 ** 9)
    if not args.unfreeze_bn:
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    n_trainable = sum(int(tf.size(v)) for v in model.trainable_variables)
    print(f"== Phase B: full fine-tune, trainable params={n_trainable} ==", flush=True)

    steps = len(train_rows) // 32
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        args.lr, decay_steps=args.epochs * steps, alpha=0.02)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )
    best_path = args.output / "best_accuracy.keras"
    monitor = "val_min_recall" if args.monitor_min_recall else "val_accuracy"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(best_path, monitor=monitor, mode="max",
                                           save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(args.output / "history.csv"),
                                     append=(args.output / "history.csv").exists()),
        tf.keras.callbacks.EarlyStopping(monitor=monitor, mode="max",
                                         patience=args.patience, restore_best_weights=True),
    ]
    if args.monitor_min_recall:
        callbacks.insert(0, MinClassRecall(validation_rows, args.size))
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2,
        callbacks=callbacks,
    )
    print(f"Phase B epochs ran: {len(history.history['loss'])}", flush=True)

    best = tf.keras.models.load_model(best_path, compile=False)
    best.compile(loss=tf.keras.losses.CategoricalCrossentropy(
                     label_smoothing=args.label_smoothing),
                 metrics=["accuracy"])

    def model_for(size):
        if size == args.size:
            return best
        resized, _ = build_model(args.backbone, size)
        copy_weights(best, resized)
        return resized

    base_acc, pred, labels, _ = predict(lambda size: best, validation_rows, [args.size])
    print(f"single-scale{args.size} flip accuracy: {base_acc:.4f}", flush=True)
    tta_acc, pred, labels, probs = predict(model_for, validation_rows, args.tta_sizes)
    print(f"multi-scale TTA accuracy: {tta_acc:.4f}", flush=True)
    report(pred, labels)

    best.save(args.output / "aircraft.keras")
    np.save(args.output / "val_probs.npy", probs)
    np.save(args.output / "val_labels.npy", np.array(labels))
    metrics = best.evaluate(val_ds, return_dict=True)
    print(f"FINAL val metrics: {metrics}", flush=True)
    (args.output / "training.json").write_text(json.dumps({
        "classes": list(LABELS), "backbone": args.backbone, "image_size": args.size,
        "init": str(args.init), "lr": args.lr, "epochs_configured": args.epochs,
        "epochs_ran": len(history.history["loss"]),
        "single_scale_flip_accuracy": base_acc,
        "multiscale_tta_accuracy": tta_acc,
        "tta_sizes": args.tta_sizes,
        "validation_metrics": {k: float(v) for k, v in metrics.items()},
        "class_weight_power": args.class_weight_power,
        "test_used_for_selection": False,
    }, indent=2))
    print(f"saved {args.output / 'aircraft.keras'}", flush=True)


if __name__ == "__main__":
    main()
