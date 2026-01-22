"""CLI entrypoint for training bird vocalisation classifiers."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from . import config, dataset, modeling, utils


ARCH_MAP = {
    "cnn": modeling.convolutional_classifier,
    "cnn_rnn": modeling.cnn_rnn_classifier,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="CSV file with columns: filepath,label",
    )
    parser.add_argument(
        "--architecture",
        choices=tuple(ARCH_MAP.keys()),
        default="cnn",
        help="Model architecture to train",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.MODEL_DIR / "bird_classifier.keras",
        help="Path to save trained model (.keras)",
    )
    parser.add_argument(
        "--classes-output",
        type=Path,
        default=config.MODEL_DIR / "classes.json",
        help="Where to store the class label list",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()

    if not args.metadata.exists():
        raise FileNotFoundError(f"Metadata file not found: {args.metadata}")

    records = dataset.load_metadata(args.metadata)

    filtered_records, dropped = dataset.filter_min_samples(records, min_samples=2)
    if dropped:
        print(
            f"Warning: Dropped {len(dropped)} classes with fewer than 2 samples to enable stratified split."
        )
    if len(filtered_records) < 2:
        raise ValueError("Insufficient data after filtering. Provide more samples per class.")

    classes = dataset.all_classes(filtered_records)
    if not classes:
        raise ValueError("No classes remain after filtering. Add more labeled audio.")

    train_records, val_records = dataset.train_validation_split(filtered_records)

    train_ds = dataset.FeatureDataset(train_records, classes)
    val_ds = dataset.FeatureDataset(val_records, classes)

    X_train, y_train = train_ds.as_arrays()
    X_val, y_val = val_ds.as_arrays()

    input_shape = X_train.shape[1:]

    model_builder = ARCH_MAP[args.architecture]
    model = model_builder(input_shape=input_shape, num_classes=len(classes))

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        ModelCheckpoint(
            filepath=str(args.output),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
    )

    utils.save_class_labels(classes, args.classes_output)

    print(f"Training complete. Best model saved to {args.output}")
    print(f"Class labels saved to {args.classes_output}")


if __name__ == "__main__":
    main()
