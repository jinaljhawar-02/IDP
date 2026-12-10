"""Subpart 1: Hindi Speech-to-Text Transcription with OpenAI Whisper.

Uses `openai-whisper` by default (avoids PyAV/av DLL issues on Windows) and
decodes normalized 16 kHz mono PCM WAV directly via stdlib `wave` + `numpy`.

Shared Team Contract:
    extract_and_transcribe(youtube_url: str, ...) -> dict
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.audio_extractor import (
    AudioExtractionResult,
    convert_to_16k_mono_wav,
    download_youtube_audio,
    resolve_ffmpeg_executable,
)

# Guard against duplicate OpenMP runtime errors common on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_WHITESPACE_RE = re.compile(r"\s+")
# Keep ASCII printable chars, Devanagari (\u0900-\u097F), and common punctuation/dashes.
_DISALLOWED_SCRIPT_RE = re.compile(r"[^\x20-\x7E\u0900-\u097F\u2013\u2014\u2018-\u201D]")
_HINGLISH_INITIAL_PROMPT = (
    "नमस्ते दोस्तों, today we are talking in Hindi and English. "
    "Keep English words and sentences in English, and Hindi in Devanagari."
)
_SAMPLE_RATE = 16000
_CHUNK_SECONDS = 30


def collapse_repeated_ngrams(text: str, max_repeats: int = 2) -> str:
    """Collapse runaway word/phrase repetitions inside a single Whisper segment."""
    words = text.split()
    if len(words) <= max_repeats:
        return text

    # First collapse 1-word and 2-word consecutive loops (e.g. "तो तो तो", "बागा लिए बागा लिए").
    for ngram_len in (1, 2, 3):
        collapsed: List[str] = []
        i = 0
        while i < len(words):
            ngram = words[i : i + ngram_len]
            if len(ngram) < ngram_len:
                collapsed.extend(words[i:])
                break
            repeats = 1
            while words[i + repeats * ngram_len : i + (repeats + 1) * ngram_len] == ngram:
                repeats += 1
            if repeats > max_repeats:
                collapsed.extend(ngram * max_repeats)
                i += repeats * ngram_len
            else:
                collapsed.append(words[i])
                i += 1
        words = collapsed

    return " ".join(words)


def normalize_transcript_text(text: str) -> str:
    """Drop foreign hallucination tokens, collapse whitespace, and cap loops."""
    tokens = [
        tok
        for tok in _WHITESPACE_RE.split(text.strip())
        if tok and not _DISALLOWED_SCRIPT_RE.search(tok)
    ]
    return collapse_repeated_ngrams(" ".join(tokens))


def _is_low_quality_segment(seg: Dict[str, Any]) -> bool:
    """Filter out obvious silence or high-compression-ratio loop hallucinations."""
    no_speech_prob = float(seg.get("no_speech_prob", 0.0) or 0.0)
    avg_logprob = float(seg.get("avg_logprob", 0.0) or 0.0)
    compression_ratio = float(seg.get("compression_ratio", 1.0) or 1.0)

    if no_speech_prob >= 0.85 and avg_logprob <= -0.9:
        return True
    if compression_ratio >= 2.4:
        return True
    return False


def deduplicate_consecutive_segments(
    segments: List[Dict[str, Any]],
    max_consecutive_repeats: int = 2,
) -> List[Dict[str, Any]]:
    """Drop low-confidence segments and Whisper silence-loop hallucinations."""
    cleaned: List[Dict[str, Any]] = []
    prev_text = ""
    repeat_count = 0

    for seg in segments:
        if _is_low_quality_segment(seg):
            continue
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


def load_pcm16_wav_as_float32(wav_path: Path | str) -> Tuple[np.ndarray, float]:
    """Load a 16 kHz mono 16-bit PCM WAV file into a float32 waveform array."""
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Audio file missing or empty: {path}")

    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        num_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        num_frames = wf.getnframes()
        raw_bytes = wf.readframes(num_frames)

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit.")

    audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if num_channels > 1:
        audio = audio.reshape(-1, num_channels).mean(axis=1)

    duration_sec = len(audio) / float(sample_rate) if sample_rate > 0 else 0.0
    return audio, duration_sec


def detect_device(device: Optional[str] = None) -> str:
    """Select CUDA if available, otherwise CPU."""
    resolved = (device or os.getenv("WHISPER_DEVICE", "")).strip().lower()
    if resolved:
        return resolved

    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _ensure_ffmpeg_on_path() -> None:
    try:
        ffmpeg_dir = str(Path(resolve_ffmpeg_executable()).parent)
        current_path = os.environ.get("PATH", "")
        if ffmpeg_dir not in current_path.split(os.pathsep):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
    except Exception:
        pass


class HindiWhisperTranscriber:
    """Fault-tolerant OpenAI Whisper wrapper tuned for Hindi & Hinglish YouTube audio."""

    def __init__(
        self,
        model_size: str = "small",
        device: Optional[str] = None,
        beam_size: Optional[int] = None,
    ) -> None:
        try:
            import whisper  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "openai-whisper is not installed. Run: python -m pip install openai-whisper"
            ) from exc

        _ensure_ffmpeg_on_path()
        self.model_size = model_size
        self.device = detect_device(device)
        # Use greedy decoding on CPU for ~3-5x speedup; beam search on GPU.
        self.beam_size = beam_size if beam_size is not None else (5 if self.device == "cuda" else 1)
        self.model = self._load_model_with_fallback(whisper)

    def _load_model_with_fallback(self, whisper_mod: Any) -> Any:
        try:
            return whisper_mod.load_model(self.model_size, device=self.device)
        except Exception as exc:
            if self.device != "cpu":
                self.device = "cpu"
                return whisper_mod.load_model(self.model_size, device="cpu")
            raise RuntimeError(
                f"Failed to load OpenAI Whisper model '{self.model_size}': {exc}"
            ) from exc

    def _detect_chunk_language(self, chunk_waveform: np.ndarray, default_lang: str) -> str:
        """Detect whether a 30s audio window is predominantly English or Hindi."""
        try:
            import whisper  # type: ignore

            padded = whisper.pad_or_trim(chunk_waveform)
            n_mels = getattr(getattr(self.model, "dims", None), "n_mels", 80)
            mel = whisper.log_mel_spectrogram(padded, n_mels=n_mels).to(self.model.device)
            _, probs = self.model.detect_language(mel)
            if probs:
                en_prob = float(probs.get("en", 0.0))
                hi_prob = float(probs.get("hi", 0.0))
                if en_prob >= 0.45 and en_prob > hi_prob:
                    return "en"
                if hi_prob > 0.0:
                    return "hi"
        except Exception:
            pass
        return default_lang

    def _transcribe_window(
        self,
        waveform: np.ndarray,
        lang: Optional[str],
        use_hinglish_prompt: bool,
    ) -> Dict[str, Any]:
        """Run Whisper on a single waveform slice with optional Hinglish prompt."""
        use_fp16 = self.device == "cuda"
        transcribe_kwargs: Dict[str, Any] = {
            "task": "transcribe",
            "fp16": use_fp16,
            "compression_ratio_threshold": 2.4,
            "logprob_threshold": -1.0,
            "no_speech_threshold": 0.6,
            "condition_on_previous_text": False,
            "verbose": False,
        }
        if lang is not None:
            transcribe_kwargs["language"] = lang
        if use_hinglish_prompt and lang != "en":
            transcribe_kwargs["initial_prompt"] = _HINGLISH_INITIAL_PROMPT
        if self.beam_size > 1:
            transcribe_kwargs["beam_size"] = self.beam_size

        return self.model.transcribe(waveform, **transcribe_kwargs)

    def transcribe_audio_file(
        self,
        audio_path: Path | str,
        language: Optional[str] = "hi",
        preserve_english: bool = True,
    ) -> Tuple[str, List[Dict[str, Any]], float]:
        """Transcribe audio, keeping English segments in English when preserve_english=True."""
        waveform, detected_duration = load_pcm16_wav_as_float32(audio_path)
        if waveform.size == 0:
            return "", [], 0.0

        requested_lang = None if not language or language.lower() == "auto" else language
        raw_segments: List[Dict[str, Any]] = []
        fallback_texts: List[str] = []

        if preserve_english and requested_lang in {"hi", None}:
            chunk_samples = _SAMPLE_RATE * _CHUNK_SECONDS
            for start_idx in range(0, len(waveform), chunk_samples):
                chunk = waveform[start_idx : start_idx + chunk_samples]
                if chunk.size < int(_SAMPLE_RATE * 0.25):
                    continue
                offset_sec = start_idx / float(_SAMPLE_RATE)
                chunk_lang = self._detect_chunk_language(chunk, default_lang=requested_lang or "hi")
                result = self._transcribe_window(
                    chunk,
                    lang=chunk_lang,
                    use_hinglish_prompt=True,
                )
                segs = result.get("segments") or []
                if segs:
                    for seg in segs:
                        raw_segments.append(
                            {
                                "start": float(seg.get("start", 0.0)) + offset_sec,
                                "end": float(seg.get("end", 0.0)) + offset_sec,
                                "text": seg.get("text", ""),
                                "no_speech_prob": seg.get("no_speech_prob", 0.0),
                                "avg_logprob": seg.get("avg_logprob", 0.0),
                                "compression_ratio": seg.get("compression_ratio", 1.0),
                            }
                        )
                else:
                    text_part = normalize_transcript_text(str(result.get("text") or ""))
                    if text_part:
                        fallback_texts.append(text_part)
        else:
            result = self._transcribe_window(
                waveform,
                lang=requested_lang,
                use_hinglish_prompt=preserve_english,
            )
            for seg in (result.get("segments") or []):
                raw_segments.append(
                    {
                        "start": seg.get("start", 0.0),
                        "end": seg.get("end", 0.0),
                        "text": seg.get("text", ""),
                        "no_speech_prob": seg.get("no_speech_prob", 0.0),
                        "avg_logprob": seg.get("avg_logprob", 0.0),
                        "compression_ratio": seg.get("compression_ratio", 1.0),
                    }
                )
            if not raw_segments:
                text_part = normalize_transcript_text(str(result.get("text") or ""))
                if text_part:
                    fallback_texts.append(text_part)

        cleaned_segments = deduplicate_consecutive_segments(raw_segments)
        if cleaned_segments:
            transcript = " ".join(seg["text"] for seg in cleaned_segments)
        else:
            transcript = " ".join(fallback_texts)

        return transcript, cleaned_segments, detected_duration


_TRANSCRIBER_CACHE: Dict[Tuple[str, str], HindiWhisperTranscriber] = {}


def get_transcriber(
    model_size: str = "small",
    device: Optional[str] = None,
) -> HindiWhisperTranscriber:
    """Return a cached Whisper transcriber instance."""
    resolved_device = detect_device(device)
    key = (model_size, resolved_device)
    if key not in _TRANSCRIBER_CACHE:
        _TRANSCRIBER_CACHE[key] = HindiWhisperTranscriber(
            model_size=model_size,
            device=resolved_device,
        )
    return _TRANSCRIBER_CACHE[key]


def extract_and_transcribe(
    youtube_url: str,
    model_size: str = "small",
    language: str = "hi",
    keep_audio: bool = False,
    output_dir: Path | str = "downloads",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Public contract function for Subpart 1.

    Downloads YouTube audio, normalizes to 16 kHz mono WAV, transcribes in Hindi,
    and returns metadata + transcript + segments + timing stats.
    """
    start_time = time.perf_counter()
    extraction: Optional[AudioExtractionResult] = None

    try:
        extraction = download_youtube_audio(youtube_url, output_dir=output_dir)
        transcriber = get_transcriber(model_size=model_size, device=device)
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
) -> Dict[str, Any]:
    """Transcribe a local audio/video file using the exact same output contract."""
    src_path = Path(audio_file)
    if not src_path.exists():
        raise FileNotFoundError(f"Audio file not found: {src_path}")

    start_time = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "normalized.wav"
        convert_to_16k_mono_wav(src_path, wav_path)

        transcriber = get_transcriber(model_size=model_size, device=device)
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
        description="Subpart 1: YouTube Audio Extractor & Hindi OpenAI Whisper Transcriber"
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
