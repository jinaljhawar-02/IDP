# Hindi YouTube Summarizer — Subpart 2 (Custom Hindi → English Translator)

This repository contains the complete, standalone **Subpart 2 (Hindi → English Translator)** module, along with dataset preparation, fine-tuning, evaluation, and unit tests.

## Shared Team Contract
- **Function:** `translate_hi_to_en(hindi_text: str) -> str` in `src/subpart2_translator.py`
- **Input:** Hindi transcript string (from Subpart 1)
- **Output:** Clean English transcript string (passed to Subpart 3)

## 1. Local Setup (Any PC)
```bash
git checkout -b feat/subpart2-translator
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Quick Inference Test (Uses Sample Hindi Text)
```bash
python -m src.subpart2_translator --input samples/sample_hi.txt
```
By default, it automatically uses `models/custom-translator/` if trained, or falls back to `Helsinki-NLP/opus-mt-hi-en`. You can also set `HI_EN_TRANSLATOR_MODEL` or pass `--model facebook/nllb-200-distilled-600M`.

## 3. Prepare Dataset (IITB + Custom Hinglish Pairs)
Add your own YouTube Hinglish sentence pairs to `samples/custom_hinglish_pairs.jsonl`, then run:
```bash
python -m training.prepare_translator_data --iitb-samples 30000
```
Outputs `data/translator/{train,val,test}.jsonl`.

## 4. Fine-Tune Translator (Run on Google Colab / GPU)
```bash
python -m training.train_translator \
  --base-model Helsinki-NLP/opus-mt-hi-en \
  --epochs 3 \
  --batch-size 16 \
  --output-dir models/custom-translator
```
To share the trained weights with Person 3 without pushing large binaries to GitHub:
```bash
huggingface-cli login
python -m training.train_translator --push-to-hub --hub-model-id <your-hf-username>/custom-hi-en-translator
```

## 5. Evaluate Base vs. Custom Model (BLEU, chrF, BERTScore)
```bash
python -m eval.eval_translator --max-samples 500 --with-bertscore
```
Results are saved to `eval/translator_results.json`.

## 6. Run Unit Tests
```bash
pytest -v
```
