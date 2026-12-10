"""Subpart 2: Hindi-to-English Translator module.

Supports both standard MarianMT (`Helsinki-NLP/opus-mt-hi-en`), fine-tuned
local checkpoints (`./models/custom-translator`), Hugging Face Hub repos,
and NLLB-200 models (`facebook/nllb-200-distilled-600M`).

Shared Team Contract:
    translate_hi_to_en(hindi_text: str) -> str
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Iterable, List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_BASE_MODEL = "Helsinki-NLP/opus-mt-hi-en"
DEFAULT_CUSTOM_DIR = Path(__file__).resolve().parent.parent / "models" / "custom-translator"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।.!?])\s+|\n+")
_WHITESPACE_RE = re.compile(r"\s+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def has_devanagari(text: str) -> bool:
    """Return True if `text` contains any Hindi/Devanagari characters."""
    return bool(_DEVANAGARI_RE.search(text))


def resolve_default_model_path() -> str:
    """Resolve the model path from env var, local checkpoint, or base HF model."""
    env_model = os.getenv("HI_EN_TRANSLATOR_MODEL", "").strip()
    if env_model:
        return env_model
    if DEFAULT_CUSTOM_DIR.exists() and (DEFAULT_CUSTOM_DIR / "config.json").exists():
        return str(DEFAULT_CUSTOM_DIR)
    return DEFAULT_BASE_MODEL


def normalize_text(text: str) -> str:
    """Collapse repeated whitespace while preserving sentence boundaries."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def split_hindi_sentences(text: str, max_words_per_chunk: int = 80) -> List[str]:
    """Split Hindi transcript into sentences and cap overly long Whisper runs.

    Args:
        text: Raw Hindi transcript text.
        max_words_per_chunk: Maximum words allowed per translation chunk so long
            unpunctuated Whisper outputs do not exceed model token limits.

    Returns:
        Ordered list of non-empty Hindi text chunks.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    raw_parts = [normalize_text(part) for part in _SENTENCE_SPLIT_RE.split(cleaned)]
    chunks: List[str] = []

    for part in raw_parts:
        if not part:
            continue
        words = part.split(" ")
        if len(words) <= max_words_per_chunk:
            chunks.append(part)
            continue
        for start in range(0, len(words), max_words_per_chunk):
            chunks.append(" ".join(words[start : start + max_words_per_chunk]))

    return chunks


def _is_nllb_model(model_name_or_path: str) -> bool:
    return "nllb" in model_name_or_path.lower()


def _resolve_nllb_eng_token_id(tokenizer: AutoTokenizer) -> Optional[int]:
    lang_map = getattr(tokenizer, "lang_code_to_id", None)
    if isinstance(lang_map, dict) and "eng_Latn" in lang_map:
        return int(lang_map["eng_Latn"])
    token_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    if token_id is not None and token_id != tokenizer.unk_token_id:
        return int(token_id)
    return None


class HindiToEnglishTranslator:
    """Batched Hindi-to-English Seq2Seq translator."""

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 16,
        max_input_length: int = 256,
        max_new_tokens: int = 256,
        num_beams: int = 4,
    ) -> None:
        self.model_name_or_path = model_name_or_path or resolve_default_model_path()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self.is_nllb = _is_nllb_model(self.model_name_or_path)

        tokenizer_kwargs = {"src_lang": "hin_Deva"} if self.is_nllb else {}
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, **tokenizer_kwargs
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

        self._forced_bos_token_id = (
            _resolve_nllb_eng_token_id(self.tokenizer) if self.is_nllb else None
        )

    def translate_sentences(self, sentences: Iterable[str]) -> List[str]:
        """Translate sentences containing Hindi while preserving pure English sentences as-is."""
        items = [normalize_text(s) for s in sentences if normalize_text(s)]
        if not items:
            return []

        results: List[str] = list(items)
        hindi_indices = [idx for idx, text in enumerate(items) if has_devanagari(text)]
        if not hindi_indices:
            return results

        hindi_items = [items[idx] for idx in hindi_indices]
        translated_hindi: List[str] = []
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
        }
        if self._forced_bos_token_id is not None:
            gen_kwargs["forced_bos_token_id"] = self._forced_bos_token_id

        with torch.no_grad():
            for start in range(0, len(hindi_items), self.batch_size):
                batch = hindi_items[start : start + self.batch_size]
                encoded = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_input_length,
                ).to(self.device)

                generated = self.model.generate(**encoded, **gen_kwargs)
                decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
                translated_hindi.extend(normalize_text(line) for line in decoded)

        for idx, translated_text in zip(hindi_indices, translated_hindi):
            results[idx] = translated_text

        return results

    def translate_text(self, hindi_text: str) -> str:
        """Translate a full Hindi transcript into a clean English transcript."""
        sentences = split_hindi_sentences(hindi_text)
        if not sentences:
            return ""
        translated = self.translate_sentences(sentences)
        return " ".join(part for part in translated if part)


_DEFAULT_TRANSLATOR_CACHE: dict[str, HindiToEnglishTranslator] = {}


def get_translator(model_name_or_path: Optional[str] = None) -> HindiToEnglishTranslator:
    """Return a cached translator instance for reuse across pipeline calls."""
    resolved = model_name_or_path or resolve_default_model_path()
    if resolved not in _DEFAULT_TRANSLATOR_CACHE:
        _DEFAULT_TRANSLATOR_CACHE[resolved] = HindiToEnglishTranslator(resolved)
    return _DEFAULT_TRANSLATOR_CACHE[resolved]


def translate_hi_to_en(
    hindi_text: str,
    model_name_or_path: Optional[str] = None,
) -> str:
    """Public contract function for Subpart 2.

    Args:
        hindi_text: Hindi transcript output from Subpart 1.
        model_name_or_path: Optional override for custom/base model path.

    Returns:
        Translated English transcript text.
    """
    if not hindi_text or not hindi_text.strip():
        return ""
    translator = get_translator(model_name_or_path)
    return translator.translate_text(hindi_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Subpart 2: Hindi to English Translator")
    parser.add_argument(
        "--input",
        type=str,
        default="samples/sample_hi.txt",
        help="Path to input Hindi text file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to save English output text.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Optional model name or local checkpoint directory.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    hindi_text = input_path.read_text(encoding="utf-8")
    english_text = translate_hi_to_en(hindi_text, model_name_or_path=args.model or None)

    print("=== English Translation ===")
    print(english_text)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(english_text, encoding="utf-8")
        print(f"\nSaved translation to: {output_path}")


if __name__ == "__main__":
    main()
