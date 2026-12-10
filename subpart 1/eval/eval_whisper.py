"""Evaluate Subpart 1 Hindi Whisper ASR using WER, CER, and RTF.

Supports either:
1. A local JSONL test file: {"audio_path": "...", "reference": "..."}
2. Public `google/fleurs` (`hi_in` test split) downloaded on demand.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
import wave
from pathlib import Path
from typing import Dict, List, Tuple

from src.audio_extractor import convert_to_16k_mono_wav
from src.subpart1_asr import get_transcriber, normalize_transcript_text

_PUNCT_RE = re.compile(r"[।.,!?;:\"'()\[\]{}\-–—]+")


def normalize_for_wer(text: str) -> str:
    """Normalize Hindi text by removing punctuation and collapsing whitespace."""
    no_punct = _PUNCT_RE.sub(" ", text)
    return normalize_transcript_text(no_punct)


def _write_pcm16_wav(wav_path: Path, samples: object, sample_rate: int) -> None:
    """Write float or int audio samples to a 16-bit mono WAV using stdlib `wave`."""
    import array

    pcm = array.array("h")
    for val in samples:
        fval = float(val)
        if -1.0 <= fval <= 1.0:
            scaled = int(max(-32768, min(32767, round(fval * 32767.0))))
        else:
            scaled = int(max(-32768, min(32767, round(fval))))
        pcm.append(scaled)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def evaluate_local_jsonl(
    test_file: Path,
    model_size: str,
    max_samples: int,
) -> Tuple[List[str], List[str], float, float]:
    """Run Whisper on local audio files listed in a JSONL file."""
    rows: List[Dict[str, str]] = []
    with test_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break

    if not rows:
        raise ValueError(f"No rows found in {test_file}")

    transcriber = get_transcriber(model_size=model_size)
    refs: List[str] = []
    hyps: List[str] = []
    total_audio_sec = 0.0
    total_proc_sec = 0.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, row in enumerate(rows):
            src_audio = Path(row["audio_path"])
            wav_path = Path(tmp_dir) / f"sample_{idx}.wav"
            convert_to_16k_mono_wav(src_audio, wav_path)

            t0 = time.perf_counter()
            hyp, _, duration = transcriber.transcribe_audio_file(wav_path, language="hi")
            total_proc_sec += time.perf_counter() - t0
            total_audio_sec += duration

            refs.append(normalize_for_wer(str(row["reference"])))
            hyps.append(normalize_for_wer(hyp))

    return refs, hyps, total_audio_sec, total_proc_sec


def evaluate_fleurs(
    model_size: str,
    max_samples: int,
) -> Tuple[List[str], List[str], float, float]:
    """Run Whisper on `google/fleurs` (`hi_in`) Hindi test samples."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("google/fleurs", "hi_in", split="test")
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    transcriber = get_transcriber(model_size=model_size)
    refs: List[str] = []
    hyps: List[str] = []
    total_audio_sec = 0.0
    total_proc_sec = 0.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, row in enumerate(ds):
            audio = row["audio"]
            wav_path = Path(tmp_dir) / f"fleurs_{idx}.wav"
            _write_pcm16_wav(wav_path, audio["array"], int(audio["sampling_rate"]))

            t0 = time.perf_counter()
            hyp, _, duration = transcriber.transcribe_audio_file(wav_path, language="hi")
            total_proc_sec += time.perf_counter() - t0
            total_audio_sec += duration

            refs.append(normalize_for_wer(str(row["transcription"])))
            hyps.append(normalize_for_wer(hyp))

    return refs, hyps, total_audio_sec, total_proc_sec


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Subpart 1 Hindi Whisper ASR")
    parser.add_argument("--test-file", type=str, default="")
    parser.add_argument("--use-fleurs", action="store_true")
    parser.add_argument("--model-size", type=str, default="small")
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--output-json", type=str, default="eval/whisper_results.json")
    args = parser.parse_args()

    if args.use_fleurs:
        refs, hyps, audio_sec, proc_sec = evaluate_fleurs(args.model_size, args.max_samples)
    elif args.test_file:
        refs, hyps, audio_sec, proc_sec = evaluate_local_jsonl(
            Path(args.test_file),
            args.model_size,
            args.max_samples,
        )
    else:
        raise ValueError("Provide either --use-fleurs or --test-file <path>.")

    try:
        import jiwer  # type: ignore
    except ImportError as exc:
        raise RuntimeError("jiwer is not installed. Run: pip install jiwer") from exc

    wer_pct = round(float(jiwer.wer(refs, hyps)) * 100.0, 2)
    cer_pct = round(float(jiwer.cer(refs, hyps)) * 100.0, 2)
    rtf = round(proc_sec / audio_sec, 3) if audio_sec > 0 else 0.0

    results = {
        "model_size": args.model_size,
        "num_samples": len(refs),
        "wer_percent": wer_pct,
        "cer_percent": cer_pct,
        "avg_rtf": rtf,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Subpart 1 Whisper Evaluation ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
