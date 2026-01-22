"""Create a mapping from BirdCLEF primary labels to scientific/common names."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_METADATA = Path("data/train_metadata.csv")
OUTPUT_JSON = Path("models/label_map.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help="CSV containing primary_label, scientific_name, common_name columns",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_JSON,
        help="Destination JSON file",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    if not args.metadata.exists():
        raise FileNotFoundError(f"Metadata file not found: {args.metadata}")

    df = pd.read_csv(args.metadata, usecols=["primary_label", "scientific_name", "common_name"])
    df = df.drop_duplicates(subset=["primary_label"])

    mapping = {
        row.primary_label: {
            "scientific_name": row.scientific_name,
            "common_name": row.common_name,
        }
        for row in df.itertuples()
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(mapping)} label entries to {args.output}")


if __name__ == "__main__":
    main()
