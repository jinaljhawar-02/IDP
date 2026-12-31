# IDP Phase 2: waveform preparation and cleaning — Anagha

This separate module extends, but does not overwrite, the existing ASR source. The old preprocessing.py mixes conversion and 80-bin log-mel extraction using librosa/Torch; it is retained for historical checkpoint reproduction. This module exposes a model-independent waveform interface for the future model team. Default: WAV decode, finite-value checks, PCM conversion, samples-first mono conversion, 16 kHz polyphase resampling. Outputs float32; no destructive trimming or gain changes by default. Float WAV output avoids silent PCM saturation; inspect flagged peaks before exporting integer PCM.

Optional DC removal, amplitude normalization, and fixed-RMS edge trimming are illustrated on an artificial waveform only. A quiet frame is not a confirmed non-speech frame. Clipping and DC flags are screening indicators, not a guarantee of signal quality. No denoising by default; aggressive noise removal requires validation against speech references. WAV only; upstream extraction should provide valid WAV. Text cleaning uses Unicode NFC and whitespace collapse without changing punctuation or language script.

## Run on Windows
Extract into your existing IDP_Local_Dataset_Audit folder so it contains audio_preprocessing/ alongside .venv/ and the audit notebook. Keep the old ASR source unchanged. Open the parent folder as before. Terminal:
    
    .\.venv\Scripts\python.exe -m pip install -r audio_preprocessing\requirements.txt
    .\.venv\Scripts\python.exe audio_preprocessing\run_preprocessing.py

Place a short real speech WAV (e.g., hindi_test.wav) in audio_preprocessing/inputs before running if available. No GPU or training. The unit tests use deterministic non-speech waveforms; the optional real WAV pass tests format/levels only. Report ZIP goes in audio_preprocessing/results/. Only the ZIP contains aggregate metrics/test evidence; cleaned WAVs remain local. No original filename or transcript exported. Do not commit inputs/, results/*.wav, or Python caches.

## Integration
prepare_audio(waveform, sr, config=None) returns (mono_float32, 16000, report). Input arrays must be samples first. read_wav(path) returns (rate, array). normalize_transcript(text) is independent of the waveform. Model-team-specific feature extraction and temporal segmentation will be designed separately. The default resampler differs from librosa and is therefore not guaranteed numerically identical. Use original preprocessing for historical checkpoints, or establish compatibility before switching.
