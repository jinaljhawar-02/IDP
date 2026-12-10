# Hindi YouTube Summarizer — Subpart 1 (Audio Extraction & Hindi Transcription)

This folder contains the standalone **Subpart 1 (YouTube Audio Extraction + Hindi Whisper ASR)** module, evaluation script (WER/CER), and unit tests.

## Shared Team Contract
- **Function:** `extract_and_transcribe(youtube_url: str) -> dict` in `src/subpart1_asr.py`
- **Input:** YouTube video URL (Hindi speech)
- **Output dict:**
  ```json
  {
    "video_id": "...",
    "title": "...",
    "duration_sec": 125.4,
    "language": "hi",
    "hindi_transcript": "...",
    "segments": [{"start": 0.0, "end": 4.2, "text": "..."}],
    "processing_time_sec": 18.7,
    "rtf": 0.149
  }
  ```

## 1. Local Setup (Any PC)
```bash
cd "subpart 1"
python -m venv .venv
# Windows PowerShell (use python.exe -m directly to avoid ExecutionPolicy / pip.exe blocks):
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux / Mac:
# source .venv/bin/activate && pip install -r requirements.txt
```
> **No manual `ffmpeg` install needed:** `imageio-ffmpeg` is included as an automatic fallback if system `ffmpeg` is not on your `PATH`. Uses `openai-whisper` + `torch==2.6.0` for Windows Application Control compatibility.

## 2. Run on a Hindi YouTube Link
```bash
python -m src.subpart1_asr --url "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" --model-size small --output-json output_subpart1.json
```
Or transcribe an already-downloaded local `.wav`/`.mp3` file:
```bash
python -m src.subpart1_asr --audio-file path/to/audio.wav --model-size small
```

## 3. Evaluate Whisper Accuracy (WER & CER)
Compare against reference Hindi transcripts (JSONL with `{"audio_path": "...", "reference": "..."}`):
```bash
python -m eval.eval_whisper --test-file samples/sample_asr_eval.jsonl --model-size small
```
Or evaluate directly on `google/fleurs` (`hi_in`) Hindi benchmark samples:
```bash
python -m eval.eval_whisper --use-fleurs --max-samples 20 --model-size small
```

## 4. Run Unit Tests
```bash
pytest -v
```
