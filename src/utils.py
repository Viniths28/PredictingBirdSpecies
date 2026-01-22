"""Utility helpers for class label persistence and convenience functions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

from . import config


def save_class_labels(labels: Iterable[str], output_path: Path | None = None) -> Path:
    output_path = output_path or (config.MODEL_DIR / "classes.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(list(labels), f, ensure_ascii=False, indent=2)
    return output_path


def load_class_labels(path: Path | None = None) -> List[str]:
    path = path or (config.MODEL_DIR / "classes.json")
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(json.load(f))


def load_label_map(path: Path | None = None) -> Dict[str, Dict[str, str]]:
    path = path or (config.MODEL_DIR / "label_map.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return dict(json.load(f))
