# IDP Phase 3 — Segmentation, feature extraction and training preparation

Extract this package into IDP_Local_Dataset_Audit alongside audio_preprocessing and .venv. Reuse the existing Python environment; no model training or data downloads. Run from the parent folder:

    .\.venv\Scripts\python.exe feature_preparation\run_features.py

This runs unit tests, a controlled 42-second artificial signal (not speech), and any cleaned WAVs from Phase 2. Results are in feature_preparation/results/feature_preparation_results.zip. This ZIP includes only aggregate diagnostics and graphs, not the raw audio, feature tensors or references. Numerical features: 16 kHz mono, 25 ms FFT, 10 ms hop, 80 Slaney Mel bands, per-band log-power normalization; NumPy implementation follows the historical recipe but has not been checked against librosa outputs/checkpoints. Inference uses 20-second windows with 2-second overlap and exact sample timestamps. The downstream recognizer must resolve duplicate text at boundaries.

## Optional actual training preparation
Copy training_manifest_template.csv to training_manifest.csv and populate only genuinely paired utterances (after Phase 2 preprocessing), each <=20 seconds with an exact verified reference. Paths may be relative to this folder or absolute; IDs must be unique. Split must be train, validation or test. No transcript is automatically assigned to inference chunks. The original experiment manifests reference dataset audio not present in the audit archive and cannot be directly used without retrieving the waveforms. Vocabulary is created only from training text; blank is 0. Unknown held-out characters are reported and not encoded; references remain in the private index for future evaluation. CTC feasibility uses the historical total stride 4 (confirm with the model team). Exact standardized duplicate audio and cross-split same-language reference overlap are rejected. This is not independent speaker verification or perceptual duplicate detection. Training tensors and reference index are private in results/private_training_features.

Commit the source files, README, template and results ZIP only. Do not upload .npy/.npz files, private references or raw recordings. No model-specific compatibility guarantee until agreed with Jinal and Pushpmithra.
