"""Prepare Hindi-to-English parallel datasets for Subpart 2 training & evaluation.

Combines public IITB Hindi-English pairs (`cfilt/iitb-english-hindi`) with
custom YouTube/Hinglish pairs (`samples/custom_hinglish_pairs.jsonl`) and writes
clean, deduplicated train/val/test JSONL splits under `data/translator/`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset

from src.subpart2_translator import normalize_text


def is_valid_pair(hi_text: str, en_text: str, min_words: int = 2, max_words: int = 80) -> bool:
    """Filter out empty, noisy, or overly long sentence pairs."""
    if not hi_text or not en_text:
        return False
    hi_words = len(hi_text.split())
    en_words = len(en_text.split())
    if hi_words < min_words or en_words < min_words:
        return False
    if hi_words > max_words or en_words > max_words:
        return False
    ratio = max(hi_words, en_words) / max(1, min(hi_words, en_words))
    return ratio <= 4.0


def load_custom_pairs(jsonl_path: Path) -> List[Dict[str, str]]:
    """Load custom JSONL rows formatted as {"hi": "...", "en": "..."}."""
    if not jsonl_path.exists():
        return []
    pairs: List[Dict[str, str]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            hi = normalize_text(str(row.get("hi", "")))
            en = normalize_text(str(row.get("en", "")))
            if is_valid_pair(hi, en):
                pairs.append({"hi": hi, "en": en, "source": "custom"})
    return pairs


def load_iitb_pairs(max_samples: int, seed: int) -> List[Dict[str, str]]:
    """Load and filter Hindi-English pairs from `cfilt/iitb-english-hindi`."""
    if max_samples <= 0:
        return []

    dataset = load_dataset("cfilt/iitb-english-hindi", split="train")
    dataset = dataset.shuffle(seed=seed)

    pairs: List[Dict[str, str]] = []
    for row in dataset:
        translation = row.get("translation") or {}
        hi = normalize_text(str(translation.get("hi", "")))
        en = normalize_text(str(translation.get("en", "")))
        if is_valid_pair(hi, en):
            pairs.append({"hi": hi, "en": en, "source": "iitb"})
        if len(pairs) >= max_samples:
            break
    return pairs


def deduplicate_pairs(pairs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Remove duplicate (hi, en) pairs while preserving order."""
    seen: set[Tuple[str, str]] = set()
    unique: List[Dict[str, str]] = []
    for item in pairs:
        key = (item["hi"], item["en"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def split_dataset(
    pairs: List[Dict[str, str]],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Shuffle and split pairs into train, val, and test lists."""
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)

    total = len(shuffled)
    test_size = max(1, int(total * test_ratio)) if total >= 10 else 0
    val_size = max(1, int(total * val_ratio)) if total >= 10 else 0

    test_split = shuffled[:test_size]
    val_split = shuffled[test_size : test_size + val_size]
    train_split = shuffled[test_size + val_size :]
    return train_split, val_split, test_split


def write_jsonl(path: Path, rows: List[Dict[str, str]]) -> None:
    """Write dataset rows to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Subpart 2 translator dataset")
    parser.add_argument(
        "--iitb-samples",
        type=int,
        default=30000,
        help="Number of IITB pairs to sample (set 0 for custom-only smoke test).",
    )
    parser.add_argument(
        "--custom-file",
        type=str,
        default="samples/custom_hinglish_pairs.jsonl",
        help="Path to custom Hinglish/YouTube JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/translator",
        help="Directory to write train.jsonl, val.jsonl, and test.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    custom_pairs = load_custom_pairs(Path(args.custom_file))
    iitb_pairs = load_iitb_pairs(args.iitb_samples, seed=args.seed)

    combined = deduplicate_pairs(custom_pairs + iitb_pairs)
    train_rows, val_rows, test_rows = split_dataset(combined, seed=args.seed)

    out_dir = Path(args.output_dir)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)

    print(
        f"Prepared {len(combined)} unique pairs "
        f"(custom={len(custom_pairs)}, iitb={len(iitb_pairs)})."
    )
    print(f"Splits saved to {out_dir}: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")


if __name__ == "__main__":
    main()
