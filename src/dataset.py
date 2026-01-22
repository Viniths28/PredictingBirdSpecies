"""Dataset utilities for preparing training/validation splits."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from . import audio_processing, config


@dataclass
class SampleRecord:
    audio_path: Path
    label: str


class FeatureDataset:
    """Loads audio files, extracts features, and returns tensors/labels."""

    def __init__(
        self,
        samples: Sequence[SampleRecord],
        classes: Sequence[str],
        feature_builder: Callable[[np.ndarray, int], np.ndarray] | None = None,
    ) -> None:
        self.samples = samples
        self.classes = list(classes)
        self.class_to_index = {c: idx for idx, c in enumerate(self.classes)}
        self.feature_builder = feature_builder or audio_processing.build_feature_tensor

    def _load_feature(self, path: Path) -> np.ndarray:
        samples, sr = audio_processing.load_audio(str(path))
        return self.feature_builder(samples, sr)

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        feature_list: List[np.ndarray] = []
        label_list: List[int] = []
        for record in self.samples:
            feature_list.append(self._load_feature(record.audio_path))
            label_list.append(self.class_to_index[record.label])
        X = np.stack(feature_list).astype(np.float32)
        y = to_categorical(label_list, num_classes=len(self.classes))
        return X, y


def load_metadata(csv_path: Path) -> List[SampleRecord]:
    df = pd.read_csv(csv_path)
    expected_columns = {"filepath", "label"}
    if not expected_columns.issubset(df.columns):
        raise ValueError(f"Metadata must contain columns: {expected_columns}")
    records = [SampleRecord(Path(row.filepath), row.label) for row in df.itertuples()]
    return records


def train_validation_split(
    records: Sequence[SampleRecord],
    test_size: float = config.VALIDATION_SPLIT,
    random_state: int = 42,
) -> tuple[List[SampleRecord], List[SampleRecord]]:
    train, val = train_test_split(
        records,
        test_size=test_size,
        stratify=[r.label for r in records],
        random_state=random_state,
    )
    return list(train), list(val)


def all_classes(records: Sequence[SampleRecord]) -> List[str]:
    return sorted({record.label for record in records})


def filter_min_samples(
    records: Sequence[SampleRecord],
    min_samples: int = 2,
) -> Tuple[List[SampleRecord], List[str]]:
    """Remove records whose class occurs fewer than min_samples times."""

    counts = Counter(record.label for record in records)
    filtered = [record for record in records if counts[record.label] >= min_samples]
    dropped_classes = [label for label, count in counts.items() if count < min_samples]
    return filtered, dropped_classes
