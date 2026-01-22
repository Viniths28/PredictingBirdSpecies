"""Generate a simple filepath/label CSV for training from BirdCLEF metadata."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TRAIN_AUDIO_DIR = Path("data/train_audio")
TRAIN_METADATA_CSV = Path("data/train_metadata.csv")
OUTPUT_CSV = Path("data/birdclef_metadata.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=TRAIN_METADATA_CSV,
        help="Original BirdCLEF metadata CSV (train_metadata.csv)",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=TRAIN_AUDIO_DIR,
        help="Root directory containing train_audio/<label>/<file>.ogg",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_CSV,
        help="Output CSV with columns: filepath,label",
    )
    parser.add_argument(
        "--min-rating",
        type=float,
        default=0.0,
        help="Optional minimum recording quality rating to filter entries",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of rows (0 = all)",
    )
    parser.add_argument(
        "--species",
        type=str,
        nargs="*",
        help="Optional whitelist of primary labels to keep",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    if not args.metadata.exists():
        raise FileNotFoundError(f"Metadata file not found: {args.metadata}")
    if not args.audio_root.exists():
        raise FileNotFoundError(f"Audio directory not found: {args.audio_root}")

    df = pd.read_csv(args.metadata)

    if args.min_rating > 0:
        df = df[df["rating"] >= args.min_rating]

    if args.species:
        df = df[df["primary_label"].isin(args.species)]

    records = []
    for row in df.itertuples():
        audio_path = args.audio_root / row.filename
        if audio_path.exists():
            records.append({"filepath": audio_path.as_posix(), "label": row.primary_label})

        if args.limit and len(records) >= args.limit:
            break

    if not records:
        raise RuntimeError("No matching audio files found. Check filters and paths.")

    output_df = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Saved {len(records)} rows to {args.output}")


if __name__ == "__main__":
    main()
