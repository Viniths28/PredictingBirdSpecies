"""Audio loading, preprocessing, segmentation, and feature extraction utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import librosa
import numpy as np

from . import config


@dataclass
class AudioSegment:
    """Container for a single audio segment."""

    samples: np.ndarray
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


def load_audio(path: str | bytes, sample_rate: int | None = None) -> Tuple[np.ndarray, int]:
    """Load an audio file and convert to mono float32."""

    target_sr = sample_rate or config.SAMPLE_RATE
    samples, sr = librosa.load(path, sr=target_sr, mono=True)
    samples = librosa.util.normalize(samples)
    return samples.astype(np.float32), sr


def frame_audio(
    samples: np.ndarray,
    sr: int,
    segment_duration: float = config.SEGMENT_DURATION,
    hop_duration: float = config.HOP_DURATION,
) -> List[AudioSegment]:
    """Split continuous audio into overlapping segments."""

    segment_len = int(segment_duration * sr)
    hop_len = int(hop_duration * sr)
    segments: List[AudioSegment] = []

    if segment_len <= 0:
        raise ValueError("Segment duration must be positive")

    for start in range(0, len(samples), hop_len):
        end = start + segment_len
        if end > len(samples):
            window = np.zeros(segment_len, dtype=np.float32)
            window[: len(samples) - start] = samples[start:]
        else:
            window = samples[start:end]
        start_time = start / sr
        end_time = start_time + segment_duration
        segments.append(AudioSegment(window, start_time, end_time))
        if end >= len(samples):
            break
    return segments


def rms_energy_db(samples: np.ndarray) -> float:
    rms = np.sqrt(np.mean(np.square(samples)) + 1e-12)
    return librosa.power_to_db(rms**2)


def detect_high_energy_segments(
    segments: Sequence[AudioSegment],
    threshold_db: float = config.MIN_SEGMENT_ENERGY_DB,
) -> List[AudioSegment]:
    """Filter segments whose RMS energy exceeds threshold."""

    return [seg for seg in segments if rms_energy_db(seg.samples) >= threshold_db]


def log_mel_spectrogram(samples: np.ndarray, sr: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=samples,
        sr=sr,
        n_fft=config.FFT_WINDOW,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)


def mfcc_features(samples: np.ndarray, sr: int) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=samples,
        sr=sr,
        n_mfcc=config.N_MFCC,
        n_fft=config.FFT_WINDOW,
        hop_length=config.HOP_LENGTH,
    )
    return mfcc.astype(np.float32)


def expected_frame_count(sr: int) -> int:
    segment_len = int(config.SEGMENT_DURATION * sr)
    frames = 1 + int(np.ceil((segment_len - config.FFT_WINDOW) / config.HOP_LENGTH))
    return max(frames, 1)


def build_feature_tensor(
    samples: np.ndarray,
    sr: int,
    include_mfcc: bool = True,
) -> np.ndarray:
    """Create a stacked feature map combining mel-spectrogram and MFCC."""

    mel = log_mel_spectrogram(samples, sr)
    target_time = expected_frame_count(sr)
    mel = librosa.util.fix_length(mel, size=target_time, axis=1)
    mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-6)
    if include_mfcc:
        mfcc = mfcc_features(samples, sr)
        mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)
        mfcc_time_aligned = librosa.util.fix_length(
            mfcc,
            size=target_time,
            axis=1,
        )  # align time dimension
        if mfcc_time_aligned.shape[0] != mel.shape[0]:
            mfcc_freq_aligned = librosa.util.fix_length(
                mfcc_time_aligned,
                size=mel.shape[0],
                axis=0,
            )
        else:
            mfcc_freq_aligned = mfcc_time_aligned
        stacked = np.stack([mel, mfcc_freq_aligned], axis=-1)
    else:
        stacked = mel[..., np.newaxis]
    return stacked.astype(np.float32)


def limit_segments(segments: Sequence[AudioSegment], max_segments: int) -> List[AudioSegment]:
    if len(segments) <= max_segments:
        return list(segments)
    return list(segments[:max_segments])


def extract_features_from_file(
    audio_path: str,
    detector_threshold: float = config.MIN_SEGMENT_ENERGY_DB,
    max_segments: int = config.MAX_SEGMENTS_PER_FILE,
) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    """Convenience helper for detection + feature extraction."""

    samples, sr = load_audio(audio_path)
    segments = frame_audio(samples, sr)
    high_energy_segments = detect_high_energy_segments(segments, detector_threshold)
    curated_segments = limit_segments(high_energy_segments, max_segments)

    feature_maps: List[np.ndarray] = []
    time_spans: List[Tuple[float, float]] = []

    for seg in curated_segments:
        feature_maps.append(build_feature_tensor(seg.samples, sr))
        time_spans.append((seg.start_time, seg.end_time))
    return feature_maps, time_spans
