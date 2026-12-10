"""Fine-tune a Hindi-to-English Seq2Seq translator (Subpart 2).

Designed to run on Google Colab / Kaggle T4 GPU or a local NVIDIA GPU.
Saves the best checkpoint to `models/custom-translator/` and optionally
pushes it to Hugging Face Hub so other team PCs can load it directly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from src.subpart2_translator import _is_nllb_model, _resolve_nllb_eng_token_id, normalize_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Subpart 2 Hindi->English Translator")
    parser.add_argument("--base-model", type=str, default="Helsinki-NLP/opus-mt-hi-en")
    parser.add_argument("--data-dir", type=str, default="data/translator")
    parser.add_argument("--output-dir", type=str, default="models/custom-translator")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id", type=str, default="")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_files = {
        "train": str(data_dir / "train.jsonl"),
        "validation": str(data_dir / "val.jsonl"),
    }
    raw_datasets = load_dataset("json", data_files=data_files)

    is_nllb = _is_nllb_model(args.base_model)
    tokenizer_kwargs = {"src_lang": "hin_Deva", "tgt_lang": "eng_Latn"} if is_nllb else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **tokenizer_kwargs)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)

    if is_nllb:
        forced_bos = _resolve_nllb_eng_token_id(tokenizer)
        if forced_bos is not None:
            model.config.forced_bos_token_id = forced_bos

    def preprocess_batch(examples: Dict[str, Any]) -> Dict[str, Any]:
        inputs = [normalize_text(text) for text in examples["hi"]]
        targets = [normalize_text(text) for text in examples["en"]]
        model_inputs = tokenizer(
            inputs,
            max_length=args.max_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=targets,
            max_length=args.max_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = raw_datasets.map(
        preprocess_batch,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
    )

    bleu_metric = evaluate.load("sacrebleu")
    chrf_metric = evaluate.load("chrf")

    def compute_metrics(eval_preds: tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds = [
            normalize_text(p)
            for p in tokenizer.batch_decode(preds, skip_special_tokens=True)
        ]
        decoded_labels = [
            [normalize_text(l)]
            for l in tokenizer.batch_decode(labels, skip_special_tokens=True)
        ]

        bleu = bleu_metric.compute(predictions=decoded_preds, references=decoded_labels)
        chrf = chrf_metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {
            "bleu": round(float(bleu["score"]), 2),
            "chrf": round(float(chrf["score"]), 2),
        }

    use_fp16 = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01,
        save_total_limit=2,
        num_train_epochs=args.epochs,
        predict_with_generate=True,
        generation_max_length=args.max_length,
        fp16=use_fp16,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id or None,
    )

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned translator to: {args.output_dir}")

    if args.push_to_hub:
        trainer.push_to_hub()
        print("Pushed fine-tuned translator to Hugging Face Hub.")


if __name__ == "__main__":
    main()
