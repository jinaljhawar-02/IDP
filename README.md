# IDP Subpart 1 — ASR evaluation framework (Anagha)

No inference, retraining, external APIs or new dependencies required. Extract into the existing IDP_Local_Dataset_Audit folder so asr_evaluation is alongside .venv, inputs, feature_preparation and audio_preprocessing.

1. Google Drive > My Drive > IDP_ASR > asr_experiment_010 > download test_predictions.csv.
2. Move it to asr_evaluation/inputs/test_predictions.csv. The existing Phase 1 inputs/test_manifest.csv remains in the parent project root.
3. Run from the VS Code terminal at the parent project root:
   
       .\.venv\Scripts\python.exe asr_evaluation\run_evaluation.py

4. Share asr_evaluation/results/evaluation_results.zip. The ZIP contains only aggregate stats, plots and test log.

## Model-independent schema
Experiment 010 CSV columns: language, reference, greedy, beam_lm. Future model exports may instead use language, reference, prediction. For measured timing include duration_seconds and inference_seconds (single prediction column), or duration_seconds and greedy_seconds/beam_lm_seconds (method-specific) in seconds. Timing is not estimated. Keep all prediction rows including blank outputs. Reference/prediction text is Unicode NFC normalized with whitespace collapse; punctuation and case are intentionally retained. For known-language decoding state that assumption. The same complete reference multiset must match the independent test manifest. For a different test set, use its corresponding manifest rather than the Phase 1 one; do not compare different test sets as though matched.

CER/WER are total edit operations divided by total reference characters/words; CER uses code points including spaces, WER whitespace-delimited words. These rates can exceed 100%. Report language-level metrics, micro aggregate, macro-average over languages, exact-match rate, empty rate and insertion/deletion/substitution counts. RTF (inference seconds / audio seconds) is available only with complete real measurements, and it describes the measured implementation and hardware. Experiment 010 saved no per-method timing in its prediction CSV. No semantic summary metrics or translation metrics are calculated; those require separate human references and summariser outputs.

Do not upload raw predictions, references, input manifest, or virtual environment. The results ZIP has no raw text. Do not tune or choose a model based on the held-out test. Metrics are diagnostic for this fixed subset, not a claim of production performance.
