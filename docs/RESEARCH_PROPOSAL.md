# Group 7 Research Proposal: Speech-to-Text & Automatic Transcript Summarizer for Afaan Oromoo Broadcasts

## 1. Problem Statement & Objective
Afaan Oromoo is a widely spoken Cushitic language written in the Latin-based **Qubee** orthography, yet it remains severely low-resource in end-to-end speech-to-summary systems. Radio and news broadcasts (e.g., BBC Afaan Oromoo, VOA, OBN) produce hours of daily spoken content with no automated transcription or summarization tooling.

**Objective:** Build and evaluate an end-to-end pipeline that:
1. Transcribes Afaan Oromoo broadcast audio into normalized Qubee text using a fine-tuned **Whisper** ASR model.
2. Summarizes the transcript into concise bulleted points using a fine-tuned **mBART** sequence-to-sequence model.
3. Quantifies how **Qubee normalization**, **subword tokenization**, and **ASR errors** affect downstream summarization quality, delivered via an interactive **Streamlit** dashboard.

## 2. Benchmarks & Datasets
| Stage | Dataset | Purpose |
| :--- | :--- | :--- |
| **ASR Training / Adaptation** | `turiabu/Sagalee` (~100h crowdsourced Oromo speech) | Domain & acoustic adaptation (published Whisper baseline: **10.82% WER**) |
| **ASR Standard Benchmark** | `google/fleurs` (`om_et`) | Standardized zero-shot vs. fine-tuned WER / CER evaluation |
| **Summarization** | `csebuetnlp/xlsum` (`oromo`, ~5.7k BBC pairs) | Fine-tuning & evaluating abstractive news summarization (ROUGE / chrF++) |
| **Broadcast Validation** | Real radio/news audio clips (BBC / VOA Afaan Oromoo) | Out-of-domain live demo & qualitative error analysis |

## 3. System Architecture
```
[Broadcast Audio (.wav/.mp3)]
        │
        ▼
[1. Audio Preprocessing (Torchaudio)]
   • Resample to 16 kHz mono, segment long audio into ≤30s chunks
        │
        ▼
[2. Speech-to-Text (Whisper-small + PEFT/LoRA, language="so" proxy, 4-beam decoding)]
   • Raw Afaan Oromoo transcript (Whisper has no Oromo token; Somali steers it to Latin script)
        │
        ▼
[3. Qubee Text Normalization]
   • Standardize hudhaa apostrophes (' / ’ / `), strip broadcast noise,
     preserve gemination (bb, dd, ...) & long vowels (aa, ee, ...)
        │
        ▼
[4. Abstractive Summarization (mBART)]
   • Generate concise bulleted summary
        │
        ▼
[5. Streamlit Dashboard]
   • Live audio transcription & summarization + tokenizer & training metrics
```

## 4. Methodology & Pipeline Stages
1. **Data Collection:** Load `google/fleurs` (`om_et`), `csebuetnlp/xlsum` (`oromo`), and `turiabu/Sagalee` via Hugging Face `datasets`.
2. **Qubee Normalization & Cleaning:** Standardize glottal stop (`hudhaa`) characters, normalize whitespace/punctuation, preserve phonemic vowel/consonant length, and clean broadcast artifacts.
3. **Subword Tokenization:** Train a custom Afaan Oromoo BPE tokenizer (`tokenizers`) and compare **token fertility** (tokens/word) against Whisper and mBART tokenizers on agglutinative words.
4. **Model Adaptation:** LoRA fine-tuning of `openai/whisper-small` (ASR) and `facebook/mbart-large-50-many-to-many-mmt` (summarization) using Hugging Face `Trainer`, logging to TensorBoard.
5. **Evaluation & Ablation:**
   - **ASR:** WER & CER (zero-shot vs. fine-tuned), decoding ablation (greedy vs. beam), seen vs. unseen sentences, dialect breakdown, and an Oromo error taxonomy (vowel length, gemination, *hudhaa*, `hin-` negation). Model selection on `Sagalee dev`; `Sagalee test` scored once.
   - **Summarization:** ROUGE-1, ROUGE-2, ROUGE-L, chrF++.
   - **Cascade Error Analysis:** Compare Oracle (clean text) vs. Zero-Shot ASR vs. Fine-Tuned ASR summaries, plus qualitative morphological error analysis.
6. **System Deployment:** Interactive **Streamlit** UI for live audio upload, transcription, bulleted summarization, and tokenizer inspection.

## 5. Speech-to-Text: Design Choices and Why
| Choice | Why |
| :--- | :--- |
| **Cascade** (ASR → normalize → summarize) instead of one speech-to-summary model | No Oromo dataset pairs broadcast audio with summaries. A cascade lets each stage use its own dataset and be measured separately. |
| **Whisper-small** (244M) | Trains on free Kaggle T4 GPUs in fp16 and runs on a 4 GB laptop GPU for the demo. |
| **LoRA** (`r=16`, attention layers, 3.5M trainable params) | Required PEFT method; keeps each run to a few hours and each adapter to 14 MB. |
| **`language="so"` (Somali) proxy** | Whisper has no Oromo token. Somali is a related Cushitic, Latin-script language. Zero-shot, Whisper still writes Arabic/Hebrew/Sinhala script; after LoRA it writes Qubee. |
| **4-beam decoding** | Measured −2.57 WER points vs. greedy with no retraining (Decision 12). |
| **Normalizer applied to references and outputs** | WER then measures words, not punctuation or casing. Doubled vowels/consonants are kept because they change meaning. |
| **Official speaker-disjoint Sagalee split** | Comparable with the dataset paper; no dev speaker appears in train. |
| **DataParallel, not DDP** | Profiling showed GPUs 84–97% busy; the data-loader fix gave only 4%, so a rewrite was not worth it (notebook 14). |

## 6. Speech-to-Text: Results So Far
| Model (`Sagalee dev`, `n=2,387`) | WER | CER |
| :--- | :--- | :--- |
| Zero-shot Whisper-small | 124.01% | 101.12% |
| LoRA `checkpoint-2000`, greedy | 32.14% | 7.25% |
| LoRA `checkpoint-2000`, 4 beams | 29.57% | 6.44% |
| LoRA continued (+1,000 steps), 4 beams | **26.54%** | **5.75%** |

- **Generalization:** 78% of dev sentences also occur in train (read by other speakers). WER on seen sentences is 25.01%, on unseen sentences 30.73%. Continued training improved both by a similar amount (−3.26 / −2.41), so the gain is not memorization.
- **Dialects:** Giddugala/Shawaa-Tuulama is hardest (41.97%); Giddugala (Shawaa) is easiest (18.87%).
- **Error types:** about 32% of one-word-for-one-word substitutions differ only in vowel length. Neither beam search nor more training reduced them. `hin-` negation drops (50 on dev) flip sentence meaning.
- **Out of domain:** `FLEURS om_et` (41 clips): 68.68% WER for `checkpoint-2000`.
- **Final `Sagalee test` score (notebook 17, scored once):** **23.29% WER / 5.13% CER** (4 beams), vs. 27.77% / 5.99% for `checkpoint-2000` with greedy decoding. Unseen test sentences: 27.77%.
- **Dialect caution:** each dialect comes from 1–5 speakers (Shawaa-Tuulama on test is one speaker), so per-dialect WER mostly reflects individual speakers.

## 7. Speech-to-Text: Benchmarks
Only the Sagalee rows share a test set; the others differ in data and protocol.

| System | Training | Test data | WER |
| :--- | :--- | :--- | :--- |
| Whisper-large-v3 ([Sagalee paper](https://arxiv.org/abs/2502.00421)) | Full fine-tune, 15 epochs | Sagalee test | 10.82% |
| Conformer from scratch (Sagalee paper) | From scratch | Sagalee test | 15.32% |
| Whisper-small ([Urgessa et al. 2026, preprint](https://doi.org/10.21203/rs.3.rs-10010573/v1)) | Full fine-tune, 12 epochs | Own 77 h corpus | 17.42% |
| Whisper-small ([WaxalNet 2026](https://arxiv.org/abs/2606.02375)) | Full fine-tune | WAXAL (spontaneous) | 24.6% |
| **Ours: Whisper-small** | **LoRA, ~2 epochs** | **Sagalee test** | **23.29%** |

Every stronger Whisper result updates all weights and trains much longer. Our training had not converged (dev WER still falling at the last checkpoint), so full fine-tuning is the next ASR step.

## 8. Speech-to-Text: Limitations and Next Steps
- **Not yet tested on real broadcast audio**; all numbers are on read speech. A 5–10 clip BBC/VOA set with verified transcripts is planned.
- **Undertrained:** attention-only LoRA for about two passes over the data.
- **Small dialect groups:** three of four dialects have ≤106 dev clips.
- **Proxy token not ablated:** Somali was not compared against alternatives.
- **Compute limits:** free Kaggle 2× T4, 12 h sessions, max 2 concurrent GPU jobs, weekly GPU quota, 20 GB output; ~7 s per LoRA step. These limits are why we trained a small adapter for ~2 epochs instead of the full model for 15.
- **Next — three-way architecture comparison** (same dev set, normalizer and buckets):
  1. Whisper-small + LoRA — done (baseline).
  2. Whisper-small, full fine-tune — tests whether the gap is how we train (WaxalNet recipe: LR 1e-4, 500 warm-up, batch 32, early stopping). ~20 GPU-hours.
  3. Meta MMS-1B with its native Oromo adapter — tests native Oromo support and letter-level output; zero-shot on `Sagalee dev` (`notebooks/18_mms_zero_shot_eval`, Decision 17) scored **`42.74%` WER / `9.19%` CER** (still `976` vowel-length-only slips), with adapter-only training (~2.5M params) as an optional follow-up. Published: 31.9% zero-shot on WAXAL Oromo.
- Also planned: broadcast evaluation and a language-model rescoring test for vowel-length errors.

Full write-up in research-paper format: [`paper/main.tex`](../paper/main.tex).
