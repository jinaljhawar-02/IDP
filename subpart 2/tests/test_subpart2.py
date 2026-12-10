"""Unit tests for Subpart 2 (Hindi-to-English Translator & Data Prep)."""

from __future__ import annotations

import json
from pathlib import Path

from src import subpart2_translator as s2
from training import prepare_translator_data as prep


def test_split_hindi_sentences_handles_devanagari_and_long_runs() -> None:
    text = "पहला वाक्य। दूसरा वाक्य? तीसरा वाक्य!\nचौथा वाक्य"
    parts = s2.split_hindi_sentences(text, max_words_per_chunk=80)
    assert parts == ["पहला वाक्य।", "दूसरा वाक्य?", "तीसरा वाक्य!", "चौथा वाक्य"]

    long_unpunctuated = " ".join(["शब्द"] * 25)
    chunked = s2.split_hindi_sentences(long_unpunctuated, max_words_per_chunk=10)
    assert [len(c.split()) for c in chunked] == [10, 10, 5]


def test_translate_hi_to_en_empty_input() -> None:
    assert s2.translate_hi_to_en("") == ""
    assert s2.translate_hi_to_en("   \n  ") == ""


def test_translate_hi_to_en_contract_with_mock(monkeypatch) -> None:
    class DummyTranslator:
        def translate_text(self, hindi_text: str) -> str:
            sentences = s2.split_hindi_sentences(hindi_text)
            return " ".join(f"[EN:{i}]" for i, _ in enumerate(sentences, start=1))

    monkeypatch.setattr(s2, "get_translator", lambda model_name_or_path=None: DummyTranslator())
    result = s2.translate_hi_to_en("नमस्ते। आज हम कोड लिखेंगे।")
    assert result == "[EN:1] [EN:2]"


def test_prepare_data_dedup_filter_and_split(tmp_path: Path) -> None:
    custom_file = tmp_path / "custom.jsonl"
    rows = [
        {"hi": "एक दो तीन", "en": "one two three"},
        {"hi": "एक दो तीन", "en": "one two three"},  # duplicate
        {"hi": "एक", "en": "one"},  # too short (<2 words)
    ] + [
        {"hi": f"वाक्य संख्या {i}", "en": f"sentence number {i}"}
        for i in range(12)
    ]
    custom_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
        encoding="utf-8",
    )

    loaded = prep.load_custom_pairs(custom_file)
    unique = prep.deduplicate_pairs(loaded)
    assert len(unique) == 13

    train_s, val_s, test_s = prep.split_dataset(unique, val_ratio=0.1, test_ratio=0.1, seed=42)
    assert len(train_s) + len(val_s) + len(test_s) == 13
    assert len(val_s) >= 1 and len(test_s) >= 1


def test_translate_sentences_keeps_pure_english_untouched() -> None:
    class BatchDict(dict):
        def to(self, device):
            return self

    class DummyTokenizer:
        def __call__(self, batch, **kwargs):
            return BatchDict({"input_ids": [[1, 2]] * len(batch)})

        def batch_decode(self, generated, skip_special_tokens=True):
            return ["Pizza here is great."] * len(generated)

    class DummyModel:
        def generate(self, **kwargs):
            return [[1, 2]] * len(kwargs["input_ids"])

    translator = s2.HindiToEnglishTranslator.__new__(s2.HindiToEnglishTranslator)
    translator.device = "cpu"
    translator.batch_size = 8
    translator.max_input_length = 128
    translator.max_new_tokens = 128
    translator.num_beams = 1
    translator._forced_bos_token_id = None
    translator.tokenizer = DummyTokenizer()
    translator.model = DummyModel()

    out = translator.translate_sentences(
        [
            "We should totally go there on a date.",
            "यहाँ का पिज़्ज़ा बहुत अच्छा है।",
            "Weekend plans are sorted!",
        ]
    )
    assert out == [
        "We should totally go there on a date.",
        "Pizza here is great.",
        "Weekend plans are sorted!",
    ]

