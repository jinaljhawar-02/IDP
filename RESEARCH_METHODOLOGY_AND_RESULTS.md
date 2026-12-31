# Multilingual YouTube summariser — methodology and preliminary experimental results

**Anagha | IDP Subpart 1 | Research contribution draft**

This document records implemented and tested work, not a finished paper or a claim that the complete system is operational. It covers the speech-data pipeline, ASR baseline and evaluation framework; team literature review and final model/summarisation results remain to be incorporated.

## 1. Aim and scope

The proposed system receives a YouTube URL and a user-selected output language, extracts authorised audio, converts speech to a text transcript, and uses a separate summarisation/translation component to return a concise summary in the requested language. This contribution addresses dataset selection and preparation, audio preprocessing, feature extraction, ASR performance assessment and integration architecture. Hindi, English and Malayalam are the initial source-language benchmark, not a claim of universal language support or of final target-language availability.

## 2. Methodology

### 2.1 Dataset selection and analysis

Google FLEURS [1,2] was selected for the existing controlled multilingual speech-recognition experiments because it provides speech-reference pairs across the three initial languages, a consistent dataset structure and designated splits. Common Voice, Kathbath and IndicVoices remain candidates for broadening speaker and domain coverage; the team-wide selection is pending Bhoomi's inventory and review of licenses and access conditions. The baseline uses the pinned FLEURS revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.

Experiment 009 constructed a training/validation subset; Experiment 010 used a fixed independent test subset. Data selection used seed 42, rejected empty/nonfinite waveforms and recordings exceeding 20 s, and checked same-language reference overlap across splits and exact waveform hashes. CTC training excluded infeasible alignments. Training reference repetitions from distinct recordings were permitted. Validation and test references were unique within language. No independent speaker-disjointness audit was possible from the saved manifests; parallel content across languages is inherent in FLEURS.

| Language | Train | Validation | Test | Train hours | Mean train duration (s) | Test unique character coverage in train vocabulary |
|---|---:|---:|---:|---:|---:|---:|
| Hindi | 2000 | 30 | 30 | 6.032 | 10.86 | 100.00% |
| English | 800 | 30 | 30 | 2.216 | 9.97 | 97.22% |
| Malayalam | 800 | 30 | 30 | 2.471 | 11.12 | 100.00% |
| **Total** | **3,600** | **90** | **90** | **10.718** | — | — |

A total of **3,780 recordings (11.285 hours)** was audited. All 12 metadata checks passed; no stored exact-audio duplicates, same-language cross-split reference overlap, invalid durations or empty references were found. The audit validates metadata and recorded hashes, not the raw signals or transcript correctness. The training pool is imbalanced (Hindi 55.56% of recordings), but historical Experiment 009 sampled 800 examples per language per epoch (2,400 presentations in a balanced epoch). English test references contain one distinct character absent from the combined training references; this is a diagnostic observation, not a reason to modify the vocabulary or tune the held-out test.

![Figure 1 — Dataset counts, duration distributions and reference lengths](figures/01_dataset_audit.png)

*Figure 1. Actual audited subset of FLEURS; not full dataset statistics.*

### 2.2 Audio preprocessing and transcript normalization

The reusable CPU-based module validates WAV data, converts PCM to floating-point, averages channels to mono, and resamples to 16 kHz using polyphase resampling. It records duration, peak, RMS, DC offset, near-full-scale fraction and quiet-frame fraction. Optional DC removal, target peak normalization (0.95) and edge trimming use a fixed -45 dBFS RMS threshold with 20 ms frames and 100 ms padding. These operations are disabled by default because their impact on recognition is not yet validated. Quiet frames are not necessarily non-speech; no speech activity detector or denoising method has been validated. The earlier checkpoint used librosa; the new resampler is not established as numerically identical.

Text preprocessing applies Unicode NFC normalization and collapses repeated whitespace while preserving script, case and punctuation. This reduces representation inconsistency without discarding language-specific characters.

On the controlled artificial 44.1 kHz stereo waveform, the optional profile produced the following outcomes:

| Quantity | Before | After |
|---|---:|---:|
| Sample rate (Hz) | 44,100 | 16,000 |
| Channels | 2 | 1 |
| Duration (s) | 2.0 | 1.2 |
| Peak amplitude | 0.24 | 0.95 |
| DC offset | 0.04 | 0.00000137 |

![Figure 2 — Waveform transformation using controlled test signal](figures/02_preprocessing.png)

*Figure 2. Artificial non-speech waveform; demonstrates numerical transformation, not improved ASR.*

The separate six-second WAV passed default processing; its duration remained unchanged, no near-full-scale samples were observed, and 59.67% of frames were below the diagnostic quiet threshold. One recording cannot establish broad speech quality or noise robustness.

### 2.3 Audio segmentation and acoustic features

The local segmentation module generates timestamped windows of at most 20 seconds, with 2 seconds of overlap (18-second hop). This preserves coverage of boundaries but requires model-specific overlap reconciliation before transcript concatenation. For paired training utterances, the original aligned reference is retained only with its own recording; no complete-video transcript is copied to every chunk.

The implemented feature method uses a 400-sample periodic Hann window (25 ms), 160-sample hop (10 ms), power spectrum, 80 Slaney-style Mel filters and dB conversion with per-band mean and variance normalization. The feature layout is time × frequency. With centered framing, the six-second test recording yielded 601 × 80 features. This implementation follows the historical recipe but numerical compatibility with the earlier librosa-based checkpoint has not been independently established.

![Figure 3 — Window positions for 42-second test waveform](figures/03_segmentation.png)

*Figure 3. Actual controlled test output: 0–20 s, 18–38 s and 36–42 s; 2001, 2001 and 601 frames respectively.*

![Figure 4 — Log-Mel features](figures/04_logmel.png)

*Figure 4. Normalized 80-band log-Mel features for the six-second WAV; visualization is not a model recognition result.*

The training preparation module accepts a manifest with clip ID, path, language, split and verified transcript. It checks exact standardized audio duplication and cross-split same-language reference overlap, creates a character vocabulary only from training text, reserves index 0 for CTC blank, and exports feature arrays with labels where encodable. For the earlier CNN stride 4, CTC feasibility requires ceil(T/4) >= L + R, where T is input frame count, L is target character count and R counts adjacent identical target symbols. The full paired audio corpus has not been exported by this new module; its labelled path was tested using controlled fixtures. Confirm feature and vocabulary contracts with the final model team.

### 2.4 Historical custom ASR baseline (Experiments 009 and 010)

The preliminary model is an original compact CNN–BiLSTM–CTC baseline, not OpenAI Whisper and not a Whisper-equivalent system. Experiment 009 warm-started the acoustic layers from the team's earlier Experiment 008 checkpoint, preserving learned classifier rows and expanding a shared character vocabulary; no pretrained external ASR was used in that baseline. The design has two stride-2 one-dimensional convolutional layers, a two-layer bidirectional LSTM and a linear character classifier with CTC. Recorded trainable parameter count: 750,984. The original training configuration specified Adam (learning rate 0.0005), batch size 16, 20 epochs and seed 42. The saved checkpoint used in Experiment 010 was epoch 17.

Experiment 010 compared greedy CTC decoding and beam search with a training-text language model; the latter used the known source language (beam width 12, top-20 nonblank candidates, LM weight 0.35, length bonus 0.75). This is not an autonomous language-identification demonstration. The baseline is an exploratory comparator, not the final team model.

### 2.5 Evaluation protocol

The evaluation framework independently rescored the saved Experiment 010 predictions against all 90 held-out references, confirming an exact reference multiset match and the same test manifest hash as the earlier audit. CER and WER are the sum of substitution, deletion and insertion operations divided by total reference characters or words, respectively. CER counts Unicode code points including spaces; WER uses whitespace-delimited tokens. The framework normalizes both references and hypotheses using NFC and whitespace collapse, retaining case and punctuation. Rates may exceed 100% if insertions are numerous. Macro averages assign equal weight to each language; micro averages weight the reference units. Exact-match and empty-prediction rates supplement error rates.

The original Experiment 010 notebook scores used its raw decoded strings, while this framework normalizes predictions consistently. Therefore the rescored CER differs slightly from the original notebook values; report the protocol explicitly and do not mix the two sets. WER is unchanged. No model selection or test-set tuning was performed as part of the rescoring.

## 3. Experimental results

### 3.1 Independent test performance (normalized rescoring)

| Language | Test n | Greedy CER | Beam+LM CER | Greedy WER | Beam+LM WER |
|---|---:|---:|---:|---:|---:|
| Hindi | 30 | 46.83% | 43.93% | 89.68% | 83.86% |
| English | 30 | 69.87% | 68.22% | 99.84% | 100.31% |
| Malayalam | 30 | 57.46% | 53.70% | 107.33% | 101.18% |
| Macro average | 90 total | 58.06% | 55.28% | 98.95% | 95.12% |
| Micro average | 90 | 57.90% | 55.08% | 97.35% | 93.66% |

![Figure 5 — Independent test error rates by language and decoding method](figures/05_asr_error_rates.png)

*Figure 5. Lower values are better. Beam+LM has access to the known source language.*

The beam+LM decoder lowered macro CER by **2.77 percentage points** and macro WER by **3.83 points** compared with greedy decoding. Hindi had the lowest error rates on this subset. English WER slightly increased from 99.84% to 100.31%, despite CER improvement. Malayalam WER remained above 100%; insertion errors can cause rates above 100%, not negative accuracy. Neither method gave any empty predictions, but neither produced an exact transcription for any of the 90 samples. Thus nonempty predictions do not demonstrate high recognition quality. The baseline error rates remain too high for reliable production summaries.

![Figure 6 — Empty prediction diagnostic](figures/06_empty_predictions.png)

*Figure 6. Zero empty predictions for both decoders; this does not imply any exact matches.*

The original notebook logged 25.5 s for the combined evaluation loop (both decoders on precomputed features). Per-example or per-decoder timing is absent from the saved predictions. Hence no comparable inference latency, real-time factor, or end-to-end video speed is reported.

### 3.2 Component verification

| Component | Evidence | Result |
|---|---|---|
| Dataset audit | Stored manifest and provenance checks | 12/12 passed |
| Preprocessing | Deterministic unit tests + one WAV | 16/16 passed; 1/1 WAV processed |
| Feature preparation | Unit tests + same WAV | 14/14 passed; 1/1 WAV processed |
| ASR evaluation | Metric tests + saved predictions | 12/12 passed; 90 references matched |
| Pipeline integration | Interface tests with mock models + real preparation | 11/11 passed; 1/1 WAV prepared |

Across the four software suites, 53 automated tests passed; these are functional tests, not independent ASR accuracy benchmarks. The same short WAV was reused, not three independent speech samples. The integration dry run measured 0.0830 s for a six-second local WAV (single measurement, hardware unspecified); this excludes recognition, summarisation/translation and video extraction. It intentionally returned `awaiting_asr_adapter` and no transcript/summary.

## 4. Proposed system architecture

```mermaid
flowchart TD
  A[Authorised YouTube URL and target language] --> B[Audio extraction - pending]
  B --> C[16 kHz mono WAV preprocessing]
  C --> D[Timestamped segmentation and model-compatible features]
  D --> E[ASR adapter - checkpoint pending]
  E --> F[Transcript alignment and source-language metadata]
  F --> G[Summarisation and translation adapter - pending]
  G --> H[Summary in requested supported language]
  E --> I[ASR evaluation framework]
  J[Verified held-out reference transcripts] --> I
  I --> K[Language-wise CER/WER and experimental graphs]
```

The local coordinator connects preprocessing and segmentation with interfaces for actual ASR and summarisation/translation. Target language codes and source language behavior must be agreed with the team. It blocks downstream summary generation on missing models, empty predictions, unresolved mixed-language chunks or unmerged overlaps. Adapter tests used explicit mock responses, never actual AI inference. Upstream YouTube extraction, model-aware overlap merging, streaming for long videos, supported target languages and final end-to-end testing are pending.

## 5. Limitations and future work

- **Domain shift:** FLEURS contains read speech; real YouTube audio may contain informal speech, multiple speakers, code-switching, music, reverberation and noise. Build an authorised, representative evaluation set with verified transcripts.
- **Scale and imbalance:** The subset is approximately 10.72 training hours for three languages; Hindi has a larger pool. Only 30 recordings per language were evaluated on the fixed held-out subset. Avoid broad claims of superiority or statistical significance.
- **Data integrity:** Exact hashes and normalized same-language text matching do not detect all perceptual duplicates, semantic overlap or speaker leakage. Raw labels and signal quality were not independently audited.
- **Model limitations:** Reported baseline is high-error and known-language beam decoding has an advantage; language identification and recognition generalization need independent validation.
- **Preprocessing:** Denoising, optional gain/DC/silence enhancements, new-versus-historical feature equivalence and their impact on CER/WER require validation.
- **System dependencies:** Final dataset inventory and extraction await Bhoomi; ASR and summarizer interfaces/checkpoints await the model team; verified long-video reference transcripts and reference summaries await coordination with Aabha and the team.
- **Final evaluation:** Record model/version, dataset version, supported languages, decoding settings, hardware and measured latency. Evaluate final ASR on fixed independent sets and separately evaluate summary factual consistency, content coverage and requested-language correctness using human-verified references. Do not substitute ASR metrics for summarisation quality.

## 6. Reproducibility and evidence

Repository destination: `subpart 1/anagha/`. Keep uploaded aggregate results archives as primary experimental evidence; the figures in this draft are unmodified copies. Record the actual code commit hashes at the time of the final paper. The audit and evaluation test manifest SHA-256 is `f524686c1b535d34b117178a499367c81793642dc703481e3afe9be43e705247`. The Experiment 009 manifest SHA-256 is `fcc1b1e95123ec36c46c49ac9033bab0715b7925263d1d0c2e6b228a23404f42`.

| Module | Primary evidence (relative to Anagha folder) |
|---|---|
| dataset selection / EDA | DATASET_SELECTION.md; 01b_dataset_audit_local.ipynb; dataset_audit_results.zip |
| audio preprocessing | audio_preprocessing/results/preprocessing_results.zip |
| segmentation / features | feature_preparation/results/feature_preparation_results.zip |
| ASR evaluation | asr_evaluation/results/evaluation_results.zip |
| pipeline integration | pipeline_integration/results/pipeline_integration_results.zip |
| historic model training / test | 09_multilingual_asr_training.ipynb; 10_multilingual_asr_test_inference.ipynb (earlier experiment notebooks) |

The filenames are the established local/previously instructed names; actual GitHub paths and commits should be checked before the final submission. Raw input audio, private manifests, references and checkpoints are not contained in this research package.

## 7. References

1. Google FLEURS dataset card: https://huggingface.co/datasets/google/fleurs (baseline pinned revision given above).
2. Conneau et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.* https://arxiv.org/abs/2205.12446
3. Internal project experiments 009 and 010; the executed dataset audit and four component/evaluation reports listed in the evidence table.

This draft is intended to be merged with the team's literature review, final dataset choice, actual model methodology and final evaluation. It is not the complete paper.
