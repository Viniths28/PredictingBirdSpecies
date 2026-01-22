"""Streamlit application for bird vocalisation detection and classification."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import streamlit as st
from streamlit_mic_recorder import mic_recorder

from src import audio_processing, config, inference, utils

st.set_page_config(
    page_title="Bird Vocalisation Detector",
    page_icon="🐦",
    layout="wide",
)

st.title("🐦 Deep Learning Bird Vocalisation Analysis")
st.caption(
    "Upload audio or record via microphone to detect and classify bird vocalisations in real time."
)


def _default_model_path() -> str:
    return str(config.MODEL_DIR / "bird_classifier.keras")


def _default_classes_path() -> str:
    return str(config.MODEL_DIR / "classes.json")


@st.cache_resource(show_spinner=False)
def load_cached_model(path_str: str | None) -> Any:
    path = Path(path_str) if path_str else None
    return inference.load_model(path)


@st.cache_data(show_spinner=False)
def load_cached_labels(path_str: str | None) -> List[str]:
    path = Path(path_str) if path_str else None
    return utils.load_class_labels(path)


@st.cache_data(show_spinner=False)
def load_cached_label_map(path_str: str | None) -> Dict[str, Dict[str, str]]:
    path = Path(path_str) if path_str else None
    return utils.load_label_map(path)


def save_bytes_to_tempfile(data: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return tmp.name


def analyze_audio_path(
    temp_path: str,
    detector_threshold: float,
    max_segments: int,
    model: Any,
    classes: Sequence[str],
):
    with st.spinner("Processing audio and extracting features..."):
        features, time_spans = audio_processing.extract_features_from_file(
            temp_path,
            detector_threshold,
            max_segments,
        )

    if not features:
        st.warning(
            "No bird-like vocalisation segments exceeded the energy threshold. Try lowering the threshold or using a different recording."
        )
        return None

    predictions = inference.predict_segments(model, features, classes)

    if not predictions:
        st.error("The model did not produce any predictions.")
        return None

    return time_spans, predictions


def render_predictions(
    time_spans: Sequence[Tuple[float, float]],
    predictions: Sequence[dict],
    confidence_cutoff: float,
    classes: Sequence[str],
    source_label: str,
    label_map: Dict[str, Dict[str, str]],
):
    rows: List[dict] = []
    for (start, end), pred in zip(time_spans, predictions):
        meta = label_map.get(pred["label"], {})
        rows.append(
            {
                "Segment": f"{start:.1f}s – {end:.1f}s",
                "Predicted Species": pred["label"],
                "Common Name": meta.get("common_name", "—"),
                "Scientific Name": meta.get("scientific_name", "—"),
                "Confidence": pred["confidence"],
            }
        )

    filtered = [row for row in rows if row["Confidence"] >= confidence_cutoff]

    st.subheader(f"Detected Bird Vocalisations – {source_label}")

    if not filtered:
        st.info(
            "No segments met the confidence threshold. Consider lowering the threshold in the sidebar to view all detections."
        )
    else:
        st.dataframe(filtered, use_container_width=True)

    with st.expander("Show raw segment-level probabilities"):
        prob_rows: List[dict] = []
        for (start, end), pred in zip(time_spans, predictions):
            base = {cls: pred["probabilities"].get(cls, 0.0) for cls in classes}
            base["Segment"] = f"{start:.1f}s – {end:.1f}s"
            if label_map:
                meta = label_map.get(pred["label"], {})
                base["Predicted Species"] = pred["label"]
                base["Common Name"] = meta.get("common_name", "—")
                base["Scientific Name"] = meta.get("scientific_name", "—")
            prob_rows.append(base)
        st.dataframe(prob_rows, use_container_width=True)


with st.sidebar:
    st.header("Configuration")
    model_path_str = st.text_input("Model file (.keras/.h5)", _default_model_path())
    classes_path_str = st.text_input("Class labels (classes.json)", _default_classes_path())
    label_map_path_str = st.text_input(
        "Label map (label_map.json)", str(config.MODEL_DIR / "label_map.json")
    )
    detector_threshold = st.slider(
        "Detector energy threshold (dB)",
        min_value=-60.0,
        max_value=0.0,
        step=1.0,
        value=float(config.MIN_SEGMENT_ENERGY_DB),
    )
    max_segments = st.slider(
        "Max segments per file",
        min_value=5,
        max_value=100,
        step=5,
        value=config.MAX_SEGMENTS_PER_FILE,
    )
    confidence_cutoff = st.slider(
        "Confidence threshold",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        value=config.DEFAULT_CONFIDENCE_THRESHOLD,
    )

classes = load_cached_labels(classes_path_str)
label_map = load_cached_label_map(label_map_path_str)

if not classes:
    st.warning(
        "No class labels found. Place a classes.json file in the models directory or provide a custom path via the sidebar."
    )
    st.stop()

try:
    model = load_cached_model(model_path_str)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

upload_tab, mic_tab = st.tabs(["Upload Audio", "Record via Microphone"])

with upload_tab:
    uploaded = st.file_uploader(
        "Upload WAV/MP3/OGG/FLAC audio",
        type=["wav", "mp3", "ogg", "flac"],
        key="file_uploader",
    )
    if uploaded:
        st.audio(uploaded)
        if st.button("Analyze Uploaded Audio", use_container_width=True):
            suffix = Path(uploaded.name).suffix or ".wav"
            uploaded_bytes = uploaded.getvalue()
            temp_path = save_bytes_to_tempfile(uploaded_bytes, suffix)
            analysis = analyze_audio_path(
                temp_path,
                detector_threshold,
                max_segments,
                model,
                classes,
            )
            Path(temp_path).unlink(missing_ok=True)
            if analysis:
                time_spans, predictions = analysis
                render_predictions(
                    time_spans,
                    predictions,
                    confidence_cutoff,
                    classes,
                    "Uploaded Audio",
                    label_map,
                )
    else:
        st.info("Upload an audio file to run detection and classification.")

with mic_tab:
    st.write("Record audio directly from your microphone (Chrome recommended).")
    recorded = mic_recorder(
        start_prompt="Start recording",
        stop_prompt="Stop recording",
        key="mic_recorder",
    )

    mic_audio_bytes = st.session_state.get("mic_audio_bytes")
    if recorded and recorded.get("bytes"):
        mic_audio_bytes = recorded["bytes"]
        st.session_state["mic_audio_bytes"] = mic_audio_bytes

    if mic_audio_bytes:
        st.audio(mic_audio_bytes)
        if st.button("Analyze Recording", key="analyze_mic", use_container_width=True):
            temp_path = save_bytes_to_tempfile(mic_audio_bytes, ".wav")
            analysis = analyze_audio_path(
                temp_path,
                detector_threshold,
                max_segments,
                model,
                classes,
            )
            Path(temp_path).unlink(missing_ok=True)
            if analysis:
                time_spans, predictions = analysis
                render_predictions(
                    time_spans,
                    predictions,
                    confidence_cutoff,
                    classes,
                    "Microphone Recording",
                    label_map,
                )
    else:
        st.info("Press 'Start recording' to capture audio from your microphone.")

st.caption(
    "Note: Accuracy depends on the quality of the trained model, dataset, and recording environment."
)
