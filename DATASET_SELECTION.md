# Subpart 1 — Dataset selection and analysis

**Contributor:** Anagha | **Project:** Multilingual YouTube summariser (IDP)

## 1. Objective

Select speech–transcript data for training and evaluating the automatic speech recognition (ASR) stage. ASR converts the source audio into a transcript; the downstream summarisation and translation stages are separate. This document concerns ASR data, not training a summariser or evaluating translated summaries.

The initial supported source languages are Hindi, English and Malayalam. Additional languages can be added after data availability, computational feasibility and evaluation have been established. This is a baseline scope, not a claim of universal language support.

## 2. Selection criteria

- Accurate paired speech and reference transcripts; appropriate language and script.
- Clear licensing and attribution; reproducible version and predefined splits.
- Sufficient recordings in all initial languages, with a manageable training subset.
- Diverse speakers and speech conditions; suitability for held-out evaluation.
- Compatibility with 16 kHz mono audio, character-based CTC and later model-specific preprocessing.
- Separate training, validation and test data; no overlap of exact waveforms or same-language reference sentences across splits.

## 3. Candidate comparison

| Dataset | Coverage and scale (published, not our subset) | Speech domain | License / source | Decision |
|---|---|---|---|---|
| Google FLEURS | 102 languages; approximately 10 hours of training supervision per language; includes Hindi, US English and Malayalam | Read speech from parallel translated sentences | CC BY 4.0 [1,2] | Selected for the existing three-language controlled ASR baseline. |
| Mozilla Common Voice | Multilingual, with language-specific releases and uneven validated hours; exact release and target-language availability to be established before use | Crowdsourced scripted speech | Scripted speech catalogue: CC0 1.0 [3]; check selected release | Candidate for additional speaker diversity; not included in current baseline. |
| AI4Bharat Kathbath | 1,684 hours across 12 Indian languages; includes Hindi and Malayalam, not English | Read speech, human-labelled | CC BY 4.0 per dataset card [4]; review upstream text-origin terms | Candidate for expanded Hindi and Malayalam supervision; not a complete three-language replacement. |
| AI4Bharat IndicVoices | 22 Indian languages; dataset card reports 23.7k total hours and 11.2k transcribed hours in its updated release | Natural speech, including extempore and conversational recordings | CC BY 4.0 per dataset card [5]; confirm conditions of chosen release | Candidate for domain-diverse Indian-language evaluation and training; requires a resource/access review. |

FLEURS provides a consistent benchmark across the selected languages and is suitable for a reproducible low-resource baseline. However, read speech is not representative of all YouTube content (background noise, music, multiple speakers, informal speech, code-switching and long recordings). FLEURS alone cannot establish YouTube transcription accuracy. A future evaluation should include separately authorised natural speech with verified references; the final production/training dataset decision must incorporate Bhoomi's dataset inventory and model-team requirements.

## 4. Existing experimental data

The previously executed multilingual baseline (experiment 009) used `google/fleurs` at revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Experiment 010 prepared an independent held-out test subset using that revision.

| Language | Train recordings | Validation recordings | Test recordings | Approx. train hours (rounded) |
|---|---:|---:|---:|---:|
| Hindi (hi_in) | 2,000 | 30 | 30 | 6.03 |
| English (en_us) | 800 | 30 | 30 | 2.22 |
| Malayalam (ml_in) | 800 | 30 | 30 | 2.47 |
| Total | 3,600 | 90 | 90 | 10.72 |

These are counts and rounded durations from the prior experimental notebook outputs, not the full FLEURS dataset. The audit notebook recomputes them directly from the saved manifests. Training incorporated 800 examples per language per epoch (2,400 examples per epoch); the larger Hindi pool is not equivalent to more Hindi presentations per epoch.

## 5. Existing data preparation

- Stream the pinned FLEURS splits with reproducible selection; use a 20-second maximum recording duration. Reject empty/nonfinite audio.
- Convert to 16 kHz mono; use 80-bin log-mel features (FFT 400, hop 160) with per-band normalisation for the existing baseline.
- Apply Unicode NFC and whitespace normalisation to transcript text; retain punctuation.
- Reject exact waveform hashes shared across selected samples and same-language text overlap between different splits. Within-training transcript repeats can represent different recordings. Validation/test use distinct same-language reference sentences.
- For CTC training, require enough post-stride frames for target characters plus adjacent repeated labels; use the actual model time-stride when adapting this to a different architecture.
- Keep split assignment, language, duration, source ID/path, transcript and SHA-256 in a manifest. No speaker identifiers are included. FLEURS reports its speaker split design [2], but this project has not independently checked speaker separation. Different encodings of the same recording, semantic duplicates, noise and incorrect transcript labels are not detectable from hashes or manifests alone.

## 6. Audit and evidence deliverables

Run `01b_dataset_audit.ipynb` against the prior 009 archive and 010 test manifest. It checks archive manifest integrity, expected counts, duration limits, nonempty and normalised references, hash validity, cross-split reference overlap and exact-audio hash duplication. It generates per-language/split counts, duration distributions, character/word counts and an informational training character coverage comparison. The audit doesn't measure recognition accuracy, acoustic quality or transcription correctness; these require audio and human references or separate model-evaluation work.

Expected output files: `dataset_summary.csv`, `dataset_quality_checks.json`, `dataset_audit_charts.png`. Upload these aggregate outputs and the executed notebook into the Anagha folder, not audio files or raw transcript manifests. Do not adjust model selection based on held-out test data.

## 7. Sources

1. Google FLEURS dataset card, license and files: https://huggingface.co/datasets/google/fleurs
2. Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech* (2022): https://arxiv.org/abs/2205.12446
3. Mozilla Common Voice datasets catalogue: https://commonvoice.mozilla.org/en/datasets
4. AI4Bharat Kathbath dataset card: https://huggingface.co/datasets/ai4bharat/Kathbath
5. AI4Bharat IndicVoices dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices

Use the source dataset's attribution and applicable license terms on reuse. For the current baseline the precise revision is fixed above; the other candidate releases are not pinned and are not approved for ingestion yet.

**Status:** Baseline dataset choice documented; empirical audit pending execution on the saved Google Drive manifests. Final team-wide dataset choice pending review.
