# Deep Learning-Based Detection and Classification of Bird Vocalisation

This project implements an end-to-end workflow for detecting and classifying bird vocalisations from continuous natural soundscape recordings using Python, TensorFlow/Keras, Librosa, and Streamlit.

## Project Structure

```
.
├── app.py                  # Streamlit UI for upload + microphone inference
├── requirements.txt        # Python dependencies
├── data/                   # Placeholder for datasets/metadata
├── models/                 # Stores trained models + label files
└── src/
    ├── audio_processing.py # Loading, segmentation, feature extraction
    ├── config.py           # Global configuration constants
    ├── dataset.py          # Metadata loading + dataset helpers
    ├── inference.py        # Model loading + prediction utilities
    ├── modeling.py         # CNN/CNN-RNN architectures
    ├── train.py            # CLI entrypoint for training
    └── utils.py            # Misc helpers (class label persistence)
```

## Getting Started

1. **Create environment & install dependencies**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```

2. **Prepare dataset**
   - Collect bird soundscape audio clips and label them per species.
   - For BirdCLEF downloads, use the helper script to convert `train_metadata.csv` into the simple `filepath,label` format expected by the trainer:
     ```bash
     python scripts/prepare_birdclef_metadata.py \
         --metadata data/train_metadata.csv \
         --audio-root data/train_audio \
         --output data/birdclef_metadata.csv \
         --min-rating 3.5        # optional quality filter
         --limit 5000            # optional cap for quick experiments
     ```
   - Otherwise, create your own CSV (e.g., `data/metadata.csv`) with columns `filepath` (absolute or relative audio path) and `label` (species name).

3. **Train a model**
   ```bash
   python -m src.train --metadata data/birdclef_metadata.csv --architecture cnn
   ```
   Training artifacts:
   - Model weights saved to `models/bird_classifier.keras` (customizable via `--output`).
   - Class label list saved to `models/classes.json` (customizable via `--classes-output`).
   - (Optional) Build a label map JSON for displaying scientific/common names in the UI:
     ```bash
     python scripts/build_label_map.py \
         --metadata data/train_metadata.csv \
         --output models/label_map.json
     ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```
   - Use the sidebar to point to the trained model and `classes.json` if placed elsewhere.
   - Provide `label_map.json` to see common/scientific names in the results table (generated via the script above).
   - *Upload tab:* Upload WAV/MP3/OGG/FLAC recordings to visualize detected segments, predicted species, and confidence scores.
   - *Microphone tab:* Capture audio directly via the browser microphone (Chrome recommended). Requires the `streamlit-mic-recorder` component included in `requirements.txt`.

## Key Features
- **Audio preprocessing**: Resampling, segmentation, energy-based detection, mel-spectrogram & MFCC extraction.
- **Deep learning models**: Configurable CNN baseline plus optional CNN-RNN architecture for temporal context.
- **Training utilities**: Stratified splits, early stopping, checkpointing, and label persistence.
- **Interactive UI**: Streamlit dashboard for easy file uploads, detection thresholds, and result visualization.

## Notes & Future Enhancements
- Accuracy depends on the quantity/quality of labeled data; consider data augmentation (SpecAugment, background mixing) for robustness.
- Energy-based detector can be replaced or augmented with a learned vocalisation detector for better noise handling.
- For deployment, explore ONNX/TFLite conversion and GPU acceleration for faster inference.

## System Requirements
- Python 3.8+
- Recommended: GPU support for TensorFlow during training
- Verified on Windows 10 environment

## License
Provide licensing details as required by your institution or project guidelines.
