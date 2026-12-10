"""Evaluate Base vs. Custom Hindi-to-English Translator on the held-out test set.

Computes SacreBLEU, chrF, and optional BERTScore, prints a comparison table,
and saves detailed metrics to `eval/translator_results.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import evaluate

from src.subpart2_translator import (
    DEFAULT_BASE_MODEL,
    HindiToEnglishTranslator,
    normalize_text,
)


def load_test_pairs(test_path: Path, max_samples: int = 0) -> List[Dict[str, str]]:
    """Load test sentence pairs from JSONL."""
    rows: List[Dict[str, str]] = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append(
                {
                    "hi": normalize_text(str(item["hi"])),
                    "en": normalize_text(str(item["en"])),
                }
            )
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def evaluate_model(
    model_path: str,
    sources: List[str],
    references: List[str],
    batch_size: int = 16,
    use_bertscore: bool = False,
) -> Dict[str, float]:
    """Run inference and compute BLEU, chrF, latency, and optional BERTScore."""
    translator = HindiToEnglishTranslator(model_path, batch_size=batch_size)

    start = time.perf_counter()
    predictions = translator.translate_sentences(sources)
    elapsed = time.perf_counter() - start

    bleu_metric = evaluate.load("sacrebleu")
    chrf_metric = evaluate.load("chrf")

    nested_refs = [[ref] for ref in references]
    bleu = bleu_metric.compute(predictions=predictions, references=nested_refs)
    chrf = chrf_metric.compute(predictions=predictions, references=nested_refs)

    results: Dict[str, float] = {
        "bleu": round(float(bleu["score"]), 2),
        "chrf": round(float(chrf["score"]), 2),
        "sentences_per_sec": round(len(sources) / max(elapsed, 1e-6), 2),
    }

    if use_bertscore:
        bertscore_metric = evaluate.load("bertscore")
        bs = bertscore_metric.compute(
            predictions=predictions,
            references=references,
            lang="en",
        )
        f1_scores = bs["f1"]
        results["bertscore_f1"] = round(sum(f1_scores) / max(len(f1_scores), 1), 4)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Subpart 2 Translator")
    parser.add_argument("--test-file", type=str, default="data/translator/test.jsonl")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--custom-model", type=str, default="models/custom-translator")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--with-bertscore", action="store_true")
    parser.add_argument("--output-json", type=str, default="eval/translator_results.json")
    args = parser.parse_args()

    pairs = load_test_pairs(Path(args.test_file), max_samples=args.max_samples)
    if not pairs:
        raise ValueError(f"No test pairs found in {args.test_file}")

    sources = [p["hi"] for p in pairs]
    references = [p["en"] for p in pairs]

    report: Dict[str, Dict[str, float]] = {}
    print(f"Evaluating Base Model: {args.base_model} on {len(pairs)} samples...")
    report["base_model"] = evaluate_model(
        args.base_model,
        sources,
        references,
        batch_size=args.batch_size,
        use_bertscore=args.with_bertscore,
    )

    custom_path = Path(args.custom_model)
    is_local_checkpoint = (custom_path / "config.json").exists()
    is_explicit_hf_repo = (
        args.custom_model != "models/custom-translator"
        and not custom_path.exists()
        and len(args.custom_model.split("/")) == 2
    )
    if is_local_checkpoint or is_explicit_hf_repo:
        print(f"Evaluating Custom Model: {args.custom_model} on {len(pairs)} samples...")
        report["custom_model"] = evaluate_model(
            args.custom_model,
            sources,
            references,
            batch_size=args.batch_size,
            use_bertscore=args.with_bertscore,
        )
    else:
        print(
            f"Skipping custom model evaluation (no checkpoint at '{args.custom_model}')."
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Translator Evaluation Results ===")
    for label, metrics in report.items():
        print(f"{label}: {metrics}")
    print(f"\nSaved metrics to: {out_path}")


if __name__ == "__main__":
    main()
