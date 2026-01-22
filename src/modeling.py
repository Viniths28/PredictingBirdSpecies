"""Model definitions and helpers for bird vocalisation classification."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import tensorflow as tf

from . import config


def convolutional_classifier(
    input_shape: Tuple[int, int, int],
    num_classes: int = config.NUM_CLASSES,
) -> tf.keras.Model:
    """Build a lightweight CNN classifier for spectrogram inputs."""

    inputs = tf.keras.layers.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D()(x)

    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D()(x)

    x = tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="cnn_bird_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def cnn_rnn_classifier(
    input_shape: Tuple[int, int, int],
    num_classes: int = config.NUM_CLASSES,
) -> tf.keras.Model:
    """Build a CNN encoder followed by BiGRU for temporal modeling."""

    inputs = tf.keras.layers.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)

    time_steps = x.shape[1]
    feature_dim = x.shape[2] * x.shape[3]
    x = tf.keras.layers.Reshape((time_steps, feature_dim))(x)

    x = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(64, return_sequences=False))(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="cnn_rnn_bird_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def latest_checkpoint(model_dir: Path | None = None) -> Path | None:
    """Return the latest .keras or .h5 file in the model directory."""

    model_dir = model_dir or config.MODEL_DIR
    candidates = sorted(model_dir.glob("*.keras")) + sorted(model_dir.glob("*.h5"))
    return candidates[-1] if candidates else None
