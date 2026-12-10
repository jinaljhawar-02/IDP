"""Subpart 1: Hindi Speech-to-Text Transcription with Faster-Whisper.

Shared Team Contract:
    extract_and_transcribe(youtube_url: str, ...) -> dict
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.audio_extractor import (
    AudioExtractionResult,
    convert_to_16k_mono_wav,
    download_youtube_audio,
)

# Guard against duplicate OpenMP runtime errors common with CTranslate2 on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_transcript_text(text: str) -> str:
    """Collapse excessive whitespace cleanly."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def deduplicate_consecutive_segments(
    segments: List[Dict[str, Any]],
    max_consecutive_repeats: int = 2,
) -> List[Dict[str, Any]]:
    """Drop Whisper silence-loop hallucinations where identical text repeats."""
    cleaned: List[Dict[str, Any]] = []
    prev_text = ""
    repeat_count = 0

    for seg in segments:
        text = normalize_transcript_text(str(seg.get("text", "")))
        if not text:
            continue

        if text == prev_text:
            repeat_count += 1
            if repeat_count >= max_consecutive_repeats:
                continue
        else:
            prev_text = text
            repeat_count = 0

        cleaned.append(
            {
                "start": round(float(seg["start"]), 2),
                "end": round(float(seg["end"]), 2),
                "text": text,
            }
        )

    return cleaned


def detect_device_and_compute_type(
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
) -> Tuple[str, str]:
    """Select safe device and compute_type without requiring PyTorch."""
    resolved_device = (device or os.getenv("WHISPER_DEVICE", "")).strip().lower()
    if not resolved_device:
        try:
            import ctranslate2  # type: ignore

            resolved_device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            resolved_device = "cpu"

    resolved_compute = (compute_type or os.getenv("WHISPER_COMPUTE_TYPE", "")).strip()
    if not resolved_compute:
        resolved_compute = "float16" if resolved_device == "cuda" else "int8"

    return resolved_device, resolved_compute


def _has_onnxruntime() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


class HindiWhisperTranscriber:
    """Fault-tolerant Faster-Whisper wrapper tuned for Hindi & Hinglish YouTube audio."""

    def __init__(
        self,
        model_size: str = "small",
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        beam_size: int = 5,
    ) -> None:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        self.model_size = model_size
        self.beam_size = beam_size
        self.device, self.compute_type = detect_device_and_compute_type(device, compute_type)
        self.model = self._load_model_with_fallback(WhisperModel)

    def _load_model_with_fallback(self, whisper_model_cls: Any) -> Any:
        """Load WhisperModel and fall back cleanly if requested compute_type is unsupported."""
        candidates = [self.compute_type]
        for fallback in ("int8", "float32"):
            if fallback not in candidates:
                candidates.append(fallback)

        last_error: Optional[Exception] = None
        for ctype in candidates:
            try:
                model = whisper_model_cls(
                    self.model_size,
                    device=self.device,
                    compute_type=ctype,
                )
                self.compute_type = ctype
                return model
            except Exception as exc:
                last_error = exc

        if self.device != "cpu":
            for ctype in ("int8", "float32"):
                try:
                    model = whisper_model_cls(
                        self.model_size,
                        device="cpu",
                        compute_type=ctype,
                    )
                    self.device = "cpu"
                    self.compute_type = ctype
                    return model
                except Exception as exc:
                    last_error = exc

        raise RuntimeError(f"Failed to load Whisper model '{self.model_size}': {last_error}")

    def transcribe_audio_file(
        self,
        audio_path: Path | str,
        language: str = "hi",
        use_vad: bool = True,
    ) -> Tuple[str, List[Dict[str, Any]], float]:
        """Transcribe an audio file to Hindi text and timestamped segments."""
        path = Path(audio_path)
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Audio file missing or empty: {path}")

        vad_enabled = bool(use_vad and _has_onnxruntime())
        transcribe_kwargs: Dict[str, Any] = {
            "language": language,
            "task": "transcribe",
            "beam_size": self.beam_size,
            "condition_on_previous_text": False,
            "vad_filter": vad_enabled,
        }
        if vad_enabled:
            transcribe_kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}

        segments_iter, info = self.model.transcribe(str(path), **transcribe_kwargs)
        raw_segments = [
            {"start": seg.start, "end": seg.end, "text": seg.text}
            for seg in segments_iter
        ]
        cleaned_segments = deduplicate_consecutive_segments(raw_segments)
        transcript = " ".join(seg["text"] for seg in cleaned_segments)
        detected_duration = float(getattr(info, "duration", 0.0) or 0.0)
        return transcript, cleaned_segments, detected_duration


_TRANSCRIBER_CACHE: Dict[Tuple[str, str, str], HindiWhisperTranscriber] = {}


def get_transcriber(
    model_size: str = "small",
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
) -> HindiWhisperTranscriber:
    """Return a cached Whisper transcriber instance."""
    resolved_device, resolved_compute = detect_device_and_compute_type(device, compute_type)
    key = (model_size, resolved_device, resolved_compute)
    if key not in _TRANSCRIBER_CACHE:
        _TRANSCRIBER_CACHE[key] = HindiWhisperTranscriber(
            model_size=model_size,
            device=resolved_device,
            compute_type=resolved_compute,
        )
    return _TRANSCRIBER_CACHE[key]


def extract_and_transcribe(
    youtube_url: str,
    model_size: str = "small",
    language: str = "hi",
    keep_audio: bool = False,
    output_dir: Path | str = "downloads",
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Public contract function for Subpart 1.

    Downloads YouTube audio, normalizes to 16 kHz mono WAV, transcribes in Hindi,
    and returns metadata + transcript + segments + timing stats.
    """
    start_time = time.perf_counter()
    extraction: Optional[AudioExtractionResult] = None

    try:
        extraction = download_youtube_audio(youtube_url, output_dir=output_dir)
        transcriber = get_transcriber(
            model_size=model_size,
            device=device,
            compute_type=compute_type,
        )
        transcript, segments, detected_duration = transcriber.transcribe_audio_file(
            extraction.audio_path,
            language=language,
        )

        duration_sec = round(extraction.duration_sec or detected_duration, 2)
        elapsed = round(time.perf_counter() - start_time, 2)
        rtf = round(elapsed / duration_sec, 3) if duration_sec > 0 else 0.0

        result: Dict[str, Any] = {
            "video_id": extraction.video_id,
            "title": extraction.title,
            "duration_sec": duration_sec,
            "language": language,
            "hindi_transcript": transcript,
            "segments": segments,
            "processing_time_sec": elapsed,
            "rtf": rtf,
        }
        if keep_audio:
            result["audio_path"] = str(extraction.audio_path)
        return result
    finally:
        if not keep_audio and extraction and extraction.audio_path.exists():
            try:
                extraction.audio_path.unlink()
            except OSError:
                pass


def transcribe_local_file(
    audio_file: Path | str,
    model_size: str = "small",
    language: str = "hi",
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Transcribe a local audio/video file using the exact same output contract."""
    src_path = Path(audio_file)
    if not src_path.exists():
        raise FileNotFoundError(f"Audio file not found: {src_path}")

    start_time = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "normalized.wav"
        convert_to_16k_mono_wav(src_path, wav_path)

        transcriber = get_transcriber(
            model_size=model_size,
            device=device,
            compute_type=compute_type,
        )
        transcript, segments, detected_duration = transcriber.transcribe_audio_file(
            wav_path,
            language=language,
        )

    duration_sec = round(detected_duration, 2)
    elapsed = round(time.perf_counter() - start_time, 2)
    rtf = round(elapsed / duration_sec, 3) if duration_sec > 0 else 0.0

    return {
        "video_id": src_path.stem,
        "title": src_path.name,
        "duration_sec": duration_sec,
        "language": language,
        "hindi_transcript": transcript,
        "segments": segments,
        "processing_time_sec": elapsed,
        "rtf": rtf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subpart 1: YouTube Audio Extractor & Hindi Whisper Transcriber"
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--url", type=str, help="YouTube video URL.")
    source_group.add_argument("--audio-file", type=str, help="Local audio/video file path.")

    parser.add_argument(
        "--model-size",
        type=str,
        default="small",
        help="Whisper model size (tiny, base, small, medium, large-v3).",
    )
    parser.add_argument("--language", type=str, default="hi")
    parser.add_argument("--keep-audio", action="store_true")
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    if args.url:
        result = extract_and_transcribe(
            args.url,
            model_size=args.model_size,
            language=args.language,
            keep_audio=args.keep_audio,
        )
    else:
        result = transcribe_local_file(
            args.audio_file,
            model_size=args.model_size,
            language=args.language,
        )

    print(f"Title: {result['title']}")
    print(f"Duration: {result['duration_sec']}s | Time: {result['processing_time_sec']}s | RTF: {result['rtf']}")
    print("\n=== Hindi Transcript ===")
    print(result["hindi_transcript"])

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved output JSON to: {out_path}")


if __name__ == "__main__":
    main()
