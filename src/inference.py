"""Model loading and prediction helpers for inference/Streamlit app."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import tensorflow as tf

from . import config, modeling


def load_model(model_path: str | Path | None = None) -> tf.keras.Model:
    model_path = Path(model_path) if model_path else modeling.latest_checkpoint()
    if model_path is None:
        raise FileNotFoundError(
            "No trained model found. Please place a .keras/.h5 file in the models directory."
        )
    return tf.keras.models.load_model(model_path)


def predict_segments(
    model: tf.keras.Model,
    features: Sequence[np.ndarray],
    classes: Sequence[str],
) -> List[dict]:
    if not features:
        return []
    batch = np.stack(features)
    probs = model.predict(batch, verbose=0)
    results: List[dict] = []
    for prob in probs:
        best_idx = int(np.argmax(prob))
        results.append(
            {
                "label": classes[best_idx],
                "confidence": float(prob[best_idx]),
                "probabilities": {cls: float(p) for cls, p in zip(classes, prob)},
            }
        )
    return results
