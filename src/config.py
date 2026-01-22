"""Central configuration for the bird vocalisation project."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# Audio processing
SAMPLE_RATE = 22_050
SEGMENT_DURATION = 5.0  # seconds
HOP_DURATION = 2.5  # seconds overlap between segments
MIN_SEGMENT_ENERGY_DB = -35.0
N_MELS = 128
N_MFCC = 40
FFT_WINDOW = 2048
HOP_LENGTH = 512

# Training
NUM_CLASSES = 10  # Adjust to dataset
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2

# Streamlit + inference
MAX_SEGMENTS_PER_FILE = 48  # safety limit for very long uploads
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
