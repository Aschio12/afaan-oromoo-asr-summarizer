# Research & Engineering Decision Log

This log records every strategic choice, empirical observation, and pivot for **Group 7: Afaan Oromoo Broadcast Speech-to-Text & Summarizer**.

---

## Decision 01: Compute & Environment Strategy
- **Context:** Local machine has an NVIDIA RTX 3050 Ti (4 GB VRAM) and Python 3.12.3. `/home/voare/Documents/AI/zero/.venv` already has PyTorch 2.14.1+cu130 and Torchaudio 2.11.0+cu130 installed.
- **Decision:** Reuse `/home/voare/Documents/AI/zero/.venv` for local data prep, tokenization analysis, baseline inference, and Streamlit UI; reserve Google Colab / Kaggle (16 GB T4) for Week 2 LoRA fine-tuning of Whisper and mBART.
- **Rationale:** Avoids redundant 2.5 GB CUDA downloads and prevents 4 GB VRAM OOM bottlenecks during seq2seq fine-tuning.

---

## Decision 02: Locked Dataset Strategy
- **ASR (Model 1 — Whisper):**
  - **Training / Adaptation:** `turiabu/Sagalee` (~100h multi-dialect Oromo speech, clean + noisy) — chosen for sufficient data volume and real-world acoustic diversity, with a published Whisper baseline (10.82% WER).
  - **Standardized Benchmark:** `google/fleurs` (`om_et`) — fast, clean 16 kHz test set for standardized Zero-Shot vs. Fine-Tuned WER/CER comparison.
- **Summarization (Model 2 — mBART):**
  - **Training & Benchmark:** `csebuetnlp/xlsum` (`oromo`) — 6,063 train / 757 val / 757 test real BBC Afaan Oromoo news article–summary pairs (outputs formatted into concise bullets per Group 7 spec).
- **Live Demo / End-to-End Validation:**
  - 3–5 real BBC / VOA Afaan Oromoo broadcast audio clips.

---

## Decision 03: Two-Stage Sequential Execution
- **Decision:** Tackle **Stage 1 (Audio → Transcript with Whisper)** end-to-end first (normalization, audio chunking, tokenization, baseline WER, LoRA fine-tuning), then tackle **Stage 2 (Transcript → Bulleted Summary with mBART)**, and finally connect both in the **Streamlit** dashboard.
- **Rationale:** Isolates each model's metrics and avoids over-engineering before Stage 1 is solid.

---

## Decision 04: Data-Driven Qubee & Audio Cleaning Rules (Step 2 Findings)
- **Empirical Findings (`01_asr_eda` & `02_asr_data_prep`):**
  1. **`Sagalee` Audio Sample Rate:** All 1,178 `test` clips are **24,000 Hz** (vs. 16,000 Hz in `FLEURS`). Resampling to 16 kHz mono (`src/audio.py`) is mandatory.
  2. **Inline `[...]` Brackets:** Both `FLEURS` (`[Weels]`) and `Sagalee` (`[tsinaatsila]`, `[kan jedhu]`) use brackets for real spoken words. Only explicit non-speech tags (`[music]`, `[muuziqaa]`, `[applause]`, `[laughter]`, `[inaudible]`, `[noise]`, `[silence]`) are stripped; general brackets are removed while preserving inner words.
  3. **Quotation Marks:** `Sagalee` uses `''` (double apostrophes) as quotes. Converting `'{2,}` to `"` before edge-apostrophe stripping prevents stray `'` from leaking into words while keeping internal *hudhaa* (`ka'uun`, `danda'an`).
  4. **Curly *Hudhaa*:** Standardizing `’`, `‘`, `` ` ``, `ʼ`, `ʻ` $\rightarrow$ `'` reduced curly apostrophes to 0 across both datasets.

---

## Decision 05: Separate Roles of `Sagalee` vs. `FLEURS`
- **`turiabu/Sagalee` (Primary ASR Dataset):** Full `train` (50,008 clips) + `dev` (2,387 clips) used for Whisper LoRA fine-tuning on Kaggle GPU (Step 5), and `test` (1,178 clips) used for primary ASR evaluation.
- **`google/fleurs` (`om_et`, 41 test clips):** Kept strictly separate as an external standardized benchmark (never merged with `Sagalee` during training).

---

## Decision 06: Lock Stage 1 (`checkpoint-2000`) & System-Level Optimization for Stage 2
- **Stage 1 Results (`05b_whisper_eval`):**
  - `turiabu/Sagalee` (`test`, `n=1,178`): **236.00% $\rightarrow$ 27.77% WER** | **102.84% $\rightarrow$ 5.99% CER**
  - `google/fleurs` (`om_et` `test`, `n=41`): **150.42% $\rightarrow$ 68.68% WER** | **86.62% $\rightarrow$ 19.66% CER**
- **Decision:** Lock `checkpoint-2000` (14 MB LoRA adapter + TensorBoard logs saved in `artifacts/`) and move to **Stage 2 (mBART Summarization)**.
- **System-Level Principle:** Optimize for the **end-to-end broadcast-to-summary objective**, not individual components in isolation. Specifically, Stage 2 will account for the mismatch between clean cased BBC articles (`XL-Sum`) and lowercased/unpunctuated Whisper ASR transcripts.

---

## Decision 07: Lock Stage 2 (`mBART-50` LoRA) & Inference Decoding Guard
- **Stage 2 Results (`08_mbart_lora_finetune`, `n=757` `XL-Sum` `oromo` test):**
  - Zero-Shot `mBART-50`: `ROUGE-1: 0.55` / `ROUGE-L: 0.54` / `chrF++: 8.73` (clean); `0.50` / `0.46` / `7.14` (ASR-style).
  - Fine-Tuned `mBART-50 + LoRA` (4 epochs, 50/50 clean+ASR mix):
    - **Clean text:** `ROUGE-1: 18.04` / `ROUGE-2: 6.72` / `ROUGE-L: 16.32` / `BLEU: 2.91` / `chrF++: 23.53`
    - **ASR-style:** `ROUGE-1: 16.83` / `ROUGE-2: 5.75` / `ROUGE-L: 14.83` / `BLEU: 1.57` / `chrF++: 23.68`
- **Inference Guard:** Qualitative review showed occasional n-gram repetition with `num_beams=2`; production inference in `src/pipeline.py` / `app.py` will enforce `no_repeat_ngram_size=3` and `repetition_penalty=1.2`, plus sentence-to-bullet formatting.

---

## Decision 08: End-to-End System Optimization & Postpone Dashboard
- **Decision:** Postpone the Streamlit UI until we establish a **real end-to-end evaluation** `(Audio + Verified Transcript + Reference Summary)`, diagnose cascade bottlenecks (`docs/SYSTEM_LIMITATIONS.md`), and optimize the complete audio-to-summary system against final summary quality & faithfulness.
- **Rationale:** Optimizing Whisper or mBART in isolation does not guarantee faithful broadcast summaries; every improvement must be measured on end-to-end output.

---

## Decision 09: Empirical Audit Findings & Controlled Experiment Plan (`09_error_and_cascade_audit`)
- **Whisper ASR (`Sagalee test`, `n=1,178`, `12,931` words):**
  - `81.9%` of errors are substitutions (`2,942` subs vs. `256` dels, `393` ins).
  - `30.4%` (`485`) of 1-to-1 substitutions are **pure vowel-length slips** (`keessa ↔ keessaa`, `irraa ↔ irra`, `dinagdee ↔ diinagdee`).
  - **Critical faithfulness failure:** Negation prefix `hin-` is dropped in frequent substitutions (`hintaane -> taane` 4x, `hinjiru -> jiru` 3x), flipping sentence polarity.
- **mBART-50 (`XL-Sum test`, `n=757`):**
  - Guarded decoding (`num_beams=4, no_repeat_ngram_size=3, repetition_penalty=1.2`) with zero retraining improved ASR-input `ROUGE-1` (`16.95 -> 18.46`), `ROUGE-L` (`14.95 -> 16.16`), `chrF++` (`23.70 -> 24.47`), cut 3-gram repetition from **`13.21% -> 0.26%`**, and cut ungrounded entities from **`15.98% -> 12.02%`**.
- **Cascade Noise Gap:** Injecting empirically calibrated Whisper noise (`~6%` CER) into `XL-Sum` dropped `ROUGE-1` from `18.46 -> 16.49` (`-1.97` pts) and raised ungrounded entities (`12.02% -> 13.47%`), proving `normalize_qubee_asr` alone under-represents real Whisper errors.
- **Controlled Experiment 1:** Train `mBART-50 + LoRA` with **1/3 clean + 1/3 `normalize_qubee_asr` + 1/3 empirically calibrated Whisper-noise** inputs on `XL-Sum train`, and evaluate on the exact same held-out `audit_report.json` benchmarks.

---

## Decision 10: Experiment 1 Results (`10_mbart_noise_aware`) — Keep Baseline `08` Adapter, Prioritize Whisper ASR
- **Setup:** Trained `mBART-50 + LoRA` (`r=16, alpha=32`, 4 epochs, `seed=42`) on `XL-Sum train` (`6,062` rows after removing 1 duplicate `train`/`validation` text) with 1/3 clean (`2,021`) + 1/3 `normalize_qubee_asr` (`2,021`) + 1/3 calibrated Whisper noise (`2,020`, including `1,762` `hin-` negation deletions), clean targets, and model selection strictly on `validation` (`757` rows, best `checkpoint-760`, `eval_rougeL=16.0`).
- **Held-Out `XL-Sum test` (`n=757`, Guarded Decoding `num_beams=4, nr=3, rp=1.2`):**
  - **Clean:** `ROUGE-1: 19.86` (+0.42 vs. `08` guarded `19.44`) | `ROUGE-2: 7.53` | `ROUGE-L: 17.91` | `chrF++: 24.69` | `repeat_3gram: 0.00%` | **`ungrounded_cap_entity: 20.08%`** (vs. `12.42%` in `08`).
  - **ASR-normalized:** `ROUGE-1: 19.21` (+0.75 vs. `08` guarded `18.46`) | `ROUGE-2: 6.74` | `ROUGE-L: 17.11` | `chrF++: 24.39` | `repeat_3gram: 0.13%` | **`ungrounded_cap_entity: 25.50%`** (vs. `12.02%` in `08`).
  - **Calibrated Whisper Noise (`28.41%` WER / `4.63%` CER):** `ROUGE-1: 16.19` | `ROUGE-2: 4.95` | `ROUGE-L: 14.34` | `chrF++: 23.08` | `repeat_3gram: 0.13%` | **`ungrounded_cap_entity: 32.10%`**.
- **Conclusion:** While noise-aware training slightly raised ROUGE-1/2/L on clean/ASR inputs and drove 3-gram repetition to `0.00%–0.13%`, training on 28.4% WER corrupted inputs caused mBART to guess/hallucinate capitalized entities at nearly double the rate (`20.08%–32.10%` vs. `12.02%–13.47%` in `08`). We preserve `artifacts/models/mbart_noise_aware_om` as an experimental artifact, **retain `08`'s `mbart_lora_om` as the default summarizer**, and proceed to **Priority 1 (Whisper ASR improvement on `Sagalee dev`)** and **Priority 4 (BBC/VOA end-to-end broadcast evaluation)** per [ENGINEERING_STRATEGY.md](ENGINEERING_STRATEGY.md).

---

## Decision 11: Locked Full `Sagalee dev` Baseline (`11_whisper_dev_baseline`, `n=2,387`)
- **Purpose:** Replace the speaker/dialect-skewed first-250 `dev` slice (`2` of `12` speakers) with an apples-to-apples baseline on **full `Sagalee dev`** (`n=2,387`, `12` speakers, `4` dialects, `27,880` ref words) under identical conditions (`language="so"`, `task="transcribe"`, greedy `num_beams=1`, `normalize_qubee_asr`), while preserving `Sagalee test` (`27.77%` WER / `5.99%` CER) untouched.
- **Zero-Shot `openai/whisper-small` (`language="so"`):** **`124.01%` WER / `101.12%` CER** (`0` word hits; outputs Arabic script even with `language="so"`).
- **Fine-Tuned `checkpoint-2000` (`language="so"`):** **`32.14%` WER / `7.25%` CER** (`6.92%` spaceless CER), `7,239` subs (`80.8%` of errors), `1,031` vowel-length-only 1-to-1 subs (`30.1%`), **`39` `hin-` negation deletions** (`21` prefix + `18` standalone).
- **Dialect Breakdown (`checkpoint-2000`):** `Wallagga-Maccaa` (`n=2,149`): `31.94%` WER; `Giddugala (Shawaa)` (`n=106`): `23.70%` WER; **`Giddugala/Shawaa-Tuulama` (`n=106`): `46.86%` WER**; `Arsii-Baale` (`n=26`): `27.62%` WER.

---

## Decision 12: W-Exp 1 Beam-Search Diagnostic (`12_whisper_beam_eval`) — Adopt `num_beams=4` as the Decoding Baseline
- **Research question:** Does `checkpoint-2000` already rank the correct Oromo words highly enough that a wider search (beam search) recovers them, without retraining?
- **Setup:** `checkpoint-2000`, full `Sagalee dev` (`n=2,387`, `27,880` ref words), `language="so"`, `task="transcribe"`, `max_new_tokens=225`, `normalize_qubee_asr`. Only the decoding strategy changed vs. Decision 11. Results: [sagalee_dev_beam_search.json](../artifacts/metrics/whisper/sagalee_dev_beam_search.json).

| Metric | Greedy (Decision 11) | `num_beams=4` | `num_beams=5` + `no_repeat_ngram_size=3` |
| :--- | :---: | :---: | :---: |
| WER | `32.14%` | **`29.57%`** | `30.90%` |
| CER / spaceless CER | `7.25%` / `6.92%` | **`6.44%` / `6.23%`** | `6.70%` / `6.48%` |
| Subs / Dels / Ins | `7,239` / `786` / `935` | `6,760` / `732` / `752` | `7,097` / `762` / `755` |
| 1-to-1 subs (total) | `3,428` | `3,437` | `3,527` |
| Vowel-length-only subs | `1,031` | `1,058` | `1,088` |
| `hin-` deletions | `39` | `40` | `37` |
| 3-gram repetition | — | `0.54%` | `0.04%` |
| `Giddugala/Shawaa-Tuulama` WER (`n=106`) | `46.86%` | `45.64%` | `45.90%` |
| Runtime (T4) | — | `1,017 s` | `1,217 s` |

- **Findings:**
  1. `num_beams=4` gives a free `-2.57` pt WER / `-0.81` pt CER gain. The gain comes from fewer insertions (`-183`) and fewer multi-word garbled spans, **not** from fixing word identity: 1-to-1 substitutions are unchanged (`3,428 -> 3,437`).
  2. **Decoding does not fix the meaning-critical errors.** Vowel-length slips (`1,031 -> 1,058`) and `hin-` deletions (`39 -> 40`) are flat, and the weakest dialect barely moves (`46.86% -> 45.64%`). These errors live in the model weights / decoder prior, not in the search.
  3. `num_beams=5 + no_repeat_ngram_size=3` is worse than `num_beams=4` despite near-zero repetition. Two variables changed at once, so the cause is unattributed (hypothesis: `no_repeat_ngram_size=3` blocks legitimate Oromo repetitions).
  4. Several top confusions are bidirectional or orthographic variants (`keessa ↔ keessaa`, `kun ↔ kuni`, `tahe -> ta'e`, `yookiin -> ykn`). Hypothesis (untested): part of this residual error is reference-spelling inconsistency in `Sagalee`, not model error.
- **Decision:** The current best configuration is **`checkpoint-2000` + `num_beams=4` (`29.57%` dev WER / `6.44%` CER)**. All future Whisper experiments are compared against this decoding baseline. Vowel length, `hin-` negation, and dialect variation require model-level changes (training / language-token experiments), not decoding changes.
- **Limitation:** Notebook 12 saved aggregate metrics only, not per-clip predictions, so beam-vs-greedy examples cannot be inspected without re-running.

---

## Decision 13: Stage 2 Summarization Audit — Task Mismatch & Input Truncation Are the Bottlenecks, Re-Check Decision 10
- **Scope:** Re-analysis of notebooks `06`–`10` plus new local measurements on the official `XL-Sum v2.0` Oromo files (same normalizers and `rouge_score` package as the notebooks; no model re-run). Full report with figures: [SUMMARIZATION_ANALYSIS.md](SUMMARIZATION_ANALYSIS.md). Data: [summarization_data_audit.json](../artifacts/metrics/mbart/summarization_data_audit.json).
- **Findings (`XL-Sum test`, `n=757`):**
  1. **Title-copy baseline beats every model:** title as summary = ROUGE-1/2/L **`24.23` / `10.21` / `22.15`** vs. `08` guarded `19.44` / `7.38` / `17.66`, although `08` receives the title as input. Lead-1 = `12.52`, Lead-2 = `13.62` (the model does beat lead copying). The published mT5 `18.70` used text-only input, so our "on par" comparison is not like-for-like. Broadcasts have no title; title-free performance is **untested**.
  2. **Truncation:** mBART-50 tokenizes Oromo at `2.79` tokens/word; median test input `876` tokens. **`86.1%`** of test inputs exceed `max_length=512` (train: `86.5%`); the model sees **`60%`** of an article on average (`88%` at `1024`).
  3. **Weak hallucination metric:** `ungrounded_cap_entity_pct` is a per-summary flag (≥1 capitalized non-initial word >3 letters absent verbatim from the source). Human references fail it **`58.4%`** of the time (`41.7%` with 5-letter prefix matching for suffixes); references average `42.8%` novel words. Our `08` model is far more extractive than its targets (high lead copy `55.2%` vs. references `0.8%`).
  4. **Invalid comparison:** `08` (`16.49`) vs. `10` (`16.19`) "simulated Whisper noise" scores come from different noise generators (notebook `09` vs. calibrated `10`) and are not comparable.
  5. **Output shape:** `88.0%` of references are one sentence (median `19` words). Sentence-to-bullet formatting (Decision 07) yields a single bullet.
- **Decision:**
  - Keep `08` + guarded decoding as the default summarizer for now.
  - Treat Decision 10's rejection of the noise-aware adapter as **provisional** until faithfulness is checked with a better method (manual audit of flagged cases or entity-level matching).
  - Rank Stage 2 bottlenecks as:
    1. Task/data mismatch: one-sentence, titled, written news vs. bulleted, untitled, spoken broadcast.
    2. Input truncation.
    3. Evaluation blind spots: only 10 of 757 predictions saved, weak faithfulness metric, no title-free or broadcast evaluation.
    4. Upstream ASR noise.
    5. Untested model choices (`sw_KE` proxy, LoRA capacity).

---

## Decision 14: Continued LoRA Training (`15_whisper_lora_continue`) — New Whisper Best `26.54%` Dev WER
- **Setup:** Resumed `checkpoint-2000` for `+1,000` steps (same LoRA `r=16` on `q/k/v/out_proj`, effective batch `32`, `2× T4`). The original checkpoint had no optimizer state, so the LR restarted at the value the original schedule had reached (`3.51e-4`, `50` warm-up steps) and decayed linearly to `0`. Checkpoints every `250` steps were scored with greedy decoding on a fixed `300`-clip dev subset (`150` seen + `150` unseen sentences, all `12` speakers). The best checkpoint (`checkpoint-1000`) was then scored on the full `Sagalee dev` set. Training took `2 h 10 min`. Results: [continued_dev_results.json](../artifacts/metrics/whisper/continued_dev_results.json), per-clip predictions: [continued_dev_predictions.csv](../artifacts/metrics/whisper/continued_dev_predictions.csv), per-clip comparison: [continued_vs_ckpt2000_per_clip.json](../artifacts/metrics/whisper/continued_vs_ckpt2000_per_clip.json), adapter: `artifacts/models/whisper_lora_om_continued/`.

| Full `Sagalee dev` WER | `checkpoint-2000` | Continued (`+1,000`) | Change |
| :--- | :--- | :--- | :--- |
| Overall, `num_beams=4` (`n=2,387`) | `29.57%` | **`26.54%`** | `-3.03` |
| Overall CER, `num_beams=4` | `6.44%` | **`5.75%`** | `-0.69` |
| Seen sentences, `num_beams=4` (`n=1,872`) | `28.27%` | `25.01%` | `-3.26` |
| Unseen sentences, `num_beams=4` (`n=503`) | `33.14%` | `30.73%` | `-2.41` |
| Overall, greedy | `32.14%` | `27.86%` | `-4.28` |
| `Giddugala/Shawaa-Tuulama`, `num_beams=4` (`n=106`) | `45.64%` | `41.97%` | `-3.67` |
| `Arsii-Baale`, `num_beams=4` (`n=26`) | `19.34%` | `19.89%` | `+0.55` (small sample) |
| Vowel-length-only substitutions, `num_beams=4` | `1,058` | `1,053` | flat |

![Continued training curves](figures/asr_research/fig5_continued_training_curves.png)
![Before vs after](figures/asr_research/fig6_continued_before_after.png)

- **Findings:**
  1. **The gain is generalization, not memorization.** Unseen-sentence WER fell `2.41` pts, close to the seen-sentence gain (`3.26`). Per clip (beam 4): `861` improved, `371` got worse, `1,155` unchanged.
  2. **Not converged.** Subset WER was still falling at the last checkpoint (`34.31 -> 30.63`), with LR already decayed to `0`. More training would likely help.
  3. **Vowel length is untouched by more training.** About `1,050` vowel-length-only slips in both runs. The gain came from fewer other lexical substitutions. Vowel length needs a different fix (model capacity, data, or an LM).
  4. Beam 4 still adds `~1.3` pts over greedy, less than before (`2.57`), as the model gets stronger.
- **Decision:** New Whisper best configuration is **continued `checkpoint-1000` + `num_beams=4` (`26.54%` dev WER / `5.75%` CER)**. This closes LoRA-on-attention work for this architecture. Full fine-tuning of `whisper-small` is the next ASR step, deferred until after the proposal ([ENGINEERING_STRATEGY.md](ENGINEERING_STRATEGY.md), item 8).
- **Limitation:** The step-0 subset WER (`34.31%`) differs from the full-dev number because it is a different, speaker-balanced subset; subset numbers are only for comparing checkpoints within this run. `Sagalee test` has not been re-scored with this adapter.

## Decision 15: Honest Summarizer Evaluation (`16_summarizer_honest_eval`) — Title-Free ROUGE-1 Is `11.32`, Below Lead-1
- **Setup:** No training. Six conditions on the full `XL-Sum` Oromo test split (`n=757`), all with guarded decoding (`num_beams=4`, `no_repeat_ngram_size=3`, `repetition_penalty=1.2`, `max_new_tokens=96`), using the shipped code in `src/` at commit `8a4e9c6`. Faithfulness uses the new entity metric in `src/summary_metrics.py` (capitalised-word runs, supported if any word shares a 5-letter prefix with the source). For bullets, copying and repetition are measured per bullet (a name recurring across bullets is not repetition; a bullet is a copy if >80% of its words come from the opening of any chunk). Results: [honest_eval_results.json](../artifacts/metrics/mbart/honest_eval_results.json), all predictions and chunks: [honest_eval_predictions.csv](../artifacts/metrics/mbart/honest_eval_predictions.csv), 50-row manual audit sheet: [faithfulness_audit_sheet.csv](../artifacts/metrics/mbart/faithfulness_audit_sheet.csv), end-to-end run: [e2e_demo_result.json](../artifacts/metrics/cascade/e2e_demo_result.json). Figures: `scripts/summarization_figures.py`.

| `XL-Sum` test (`n=757`) | ROUGE-1 / 2 / L | chrF++ | Words | Copies opening | Summaries with unsupported name |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A. `08`, title + article, 512 tok (old protocol) | `19.46` / `7.39` / `17.69` | `24.43` | `12.0` | `12.6%` | `0.5%` |
| **B. `08`, article only, 512 tok** | **`11.32` / `2.97` / `9.74`** | `21.83` | `14.7` | `55.5%` | `1.5%` |
| C. `08`, article only, 1,024 tok | `11.35` / `2.91` / `9.77` | `21.45` | `14.3` | `52.1%` | `1.6%` |
| D. `08`, ASR-style article (lowercase, no punctuation) | `10.87` / `2.67` / `9.37` | `20.71` | `14.6` | `45.6%` | `2.6%` |
| E. `08`, ASR-style article → bullets (pipeline) | `10.80` / `2.44` / `8.60` | **`25.77`** | `38.8` | `47.8%` of bullets | `6.1%` |
| A10. Noise-aware `10`, title + article | `19.97` / `7.55` / `17.97` | `24.76` | `12.0` | `9.8%` | `2.6%` |
| Lead-1 / Lead-2 (first sentence(s), Decision 13) | `12.52` / `13.62` ROUGE-1 | — | — | — | — |
| Human reference summaries | — | — | `19.3` | `0%` | `20.9%` |
| Published, article only: mT5-base / AfriTeVa V2 Large | `18.70` / `22.1` ROUGE-1 | — | — | — | — |

![Fair comparison](figures/summarization/fig6_fair_comparison.png)
![Title dependence](figures/summarization/fig7_title_dependence.png)
![Bullets and faithfulness](figures/summarization/fig8_bullets_and_faithfulness.png)

- **Findings:**
  1. **The old `19.44` came from the title.** Condition A reproduces it (`19.46`). Without the title the score falls to `11.32`, below copying the first sentence (`12.52`) and far below published article-only models (`18.5`–`22.1`).
  2. **Without the title, the model copies.** `55.5%` of title-free summaries take >80% of their words from the first 300 characters, against `0%` for the human references.
  3. **Longer input does not help this adapter.** 1,024 tokens scores the same as 512 (`11.35` vs `11.32`); it was trained on 512-token inputs that started with the title.
  4. **Pipeline bullets match single summaries on ROUGE and beat them on chrF++.** `2.61` bullets per article on average (`17.7%` get one bullet); the best single bullet averages `13.44` ROUGE-1.
  5. **Unsupported names are rare** (`0.5`–`6.1%` of summaries, against `20.9%` for references), largely because the model copies. The lowercase ASR-style conditions hide some names, so their rates are lower bounds.
  6. **Decision 10 re-check:** the noise-aware `10` adapter is `+0.51` ROUGE-1 over `08` with title, but has more summaries with an unsupported name (`2.6%` vs `0.5%`). Neither condition reflects broadcast use (both take the title), so `08` stays the default; the difference is too small to justify a switch.
  7. **End to end:** `24` concatenated `Sagalee dev` clips (`215 s` of audio) → `28.31%` transcript WER → `3` bullets, in `12.4 s` ASR + `1.8 s` summarization on a T4.
- **Decision:** Report **`11.32` ROUGE-1 (article only)** as the summarizer's headline score, with the title-fed `19.46` shown only for comparison with earlier work. Keep `08` + guarded decoding + chunked bullets in the pipeline. The fix is retraining without the title (Decision 13 bottleneck 1), not longer inputs or the noise-aware data; not started.
- **Limitation:** The test set is written news with one-sentence references, not broadcasts. The entity metric is a heuristic; the 50-row audit sheet has not been labelled yet.

---

## Decision 16: Final `Sagalee test` Score (`17_whisper_test_eval`) — `23.29%` WER, Scored Once
- **Setup:** Both adapters scored once on `Sagalee test` (`n=1,178`, `12,931` ref words, `8` speakers, `0` in train), same normalizer, greedy and `num_beams=4`. Sentence overlap with train: `999` seen, `7` near-duplicate, `172` unseen (`85%` seen vs. `78%` on dev). Results: [sagalee_test_final.json](../artifacts/metrics/whisper/sagalee_test_final.json), predictions: [sagalee_test_predictions.csv](../artifacts/metrics/whisper/sagalee_test_predictions.csv).

| `Sagalee test` | WER | CER | Seen WER | Unseen WER |
| :--- | :--- | :--- | :--- | :--- |
| `checkpoint-2000`, greedy | `27.77%` | `5.99%` | `26.72%` | `32.11%` |
| `checkpoint-2000`, beam 4 | `25.92%` | `5.50%` | `24.73%` | `30.83%` |
| Continued, greedy | `24.29%` | `5.33%` | `23.11%` | `29.09%` |
| **Continued, beam 4** | **`23.29%`** | **`5.13%`** | `22.20%` | `27.77%` |

- **Findings:**
  1. Re-scoring `checkpoint-2000` reproduces Decision 06 exactly (`27.77%` / `5.99%`), so the protocol is unchanged.
  2. The dev ranking holds on test: continued + beam 4 is best; total gain over the original greedy result is `-4.48` pts.
  3. **Dialect results are speaker effects.** Each test dialect comes from 1–5 speakers. `Giddugala/Shawaa-Tuulama` is the hardest dev dialect (`41.97%`) but the easiest on test (`16.18%`, one speaker, `213` clips). No dialect conclusion is drawn.
  4. Vowel-length-only slips remain `~30%` of 1-to-1 substitutions (`447` of `1,486`).
- **Decision:** Report **`23.29%` WER / `5.13%` CER** as the final `Sagalee test` result for Whisper-small + LoRA. `Sagalee test` is now spent for this architecture; future comparisons (full fine-tuning, MMS-1B) select on `Sagalee dev` and are scored on test once at the end.

---

## Decision 17: MMS-1B Zero-Shot Architecture Comparison (`18_mms_zero_shot_eval`) — `42.74%` Dev WER
- **Setup:** `facebook/mms-1b-all` with its native Oromo CTC adapter (`orm`, greedy CTC, no LM), evaluated zero-shot (no Sagalee training) on the full `Sagalee dev` split (`n=2,387`, `116.3 s` on T4), using the same Qubee normalizer and seen/unseen buckets. Results: [mms_zero_shot_dev.json](../artifacts/metrics/mms/mms_zero_shot_dev.json), predictions: [mms_zero_shot_dev_predictions.csv](../artifacts/metrics/mms/mms_zero_shot_dev_predictions.csv).

| `Sagalee dev` (`n=2,387`) | WER | CER | Seen (`1,872`) | Unseen (`503`) |
| :--- | :--- | :--- | :--- | :--- |
| Whisper-small zero-shot (`language="so"`) | `124%` | — | — | — |
| **MMS-1B (`orm`), zero-shot** | **`42.74%`** | **`9.19%`** | `41.37%` | `46.00%` |
| Whisper-small + LoRA continued, beam 4 | `26.54%` | `5.75%` | `25.01%` | `30.73%` |

- **Findings:**
  1. Native Oromo CTC (`orm`) beats zero-shot Whisper by `~81` WER points (`42.74%` vs. `124%`) with zero Sagalee training, but trails our fine-tuned Whisper-small + LoRA (`26.54%`) by `16.20` points.
  2. Vowel-length-only substitutions remain high even with a native letter-level Oromo adapter (`976` of `3,706` 1-to-1 substitutions, `26.3%`), alongside `150` gemination-only slips, `15` *hudhaa*-only slips, and `52` `hin-` negation deletions.
- **Decision:** Keep Whisper-small + LoRA as the ASR model (`26.54%` dev / `23.29%` test). MMS-1B adapter fine-tuning remains an optional comparison if compute permits, but zero-shot MMS-1B does not eliminate vowel-length errors on its own.

---

## Decision 18: Title-Free mBART-50 LoRA (`19_mbart_title_free`) — Lead-Copying Cut `55.5% -> 20.0%`
- **Setup:** Trained `facebook/mbart-large-50-many-to-many-mmt` with LoRA (`r=16`, `alpha=32`, attention projections) strictly on **title-free** `XL-Sum` Oromo (`text -> summary`, `n=6,062` train after filtering 1 row, `757` val), using a deterministic 50% clean Qubee + 50% ASR-style (lowercased, unpunctuated) input mix (`6,148 s` on T4; best checkpoint at step `760`, val ROUGE-L `9.62`). Evaluated on the full `XL-Sum` test split (`n=757`) with the shipped `src/` pipeline and guarded decoding. Adapter: [mbart_title_free_om](../artifacts/models/mbart_title_free_om/), results: [mbart_title_free_eval_results.json](../artifacts/metrics/mbart/mbart_title_free_eval_results.json), audit sheet: [mbart_title_free_audit_sheet.csv](../artifacts/metrics/mbart/mbart_title_free_audit_sheet.csv).

| `XL-Sum` test (`n=757`) | ROUGE-1 / 2 / L (`08` -> `19`) | chrF++ (`08` -> `19`) | Copies opening (`08` -> `19`) | Unsupported entity (`08` -> `19`) |
| :--- | :--- | :--- | :--- | :--- |
| B. Article only, 512 tok | `11.32 / 2.97 / 9.74` -> **`11.75 / 3.07 / 10.18`** | `21.83` -> `21.49` | `55.5%` -> **`19.95%`** | `1.5%` -> `4.23%` |
| C. Article only, 1,024 tok | `11.35 / 2.91 / 9.77` -> `11.40 / 3.01 / 9.94` | `21.45` -> `21.43` | `52.1%` -> `15.59%` | `1.6%` -> `6.08%` |
| D. ASR-style, 512 tok | `10.87 / 2.67 / 9.37` -> **`11.05 / 2.62 / 9.54`** | `20.71` -> `20.87` | `45.6%` -> **`15.32%`** | `2.6%` -> `10.17%` |
| E. ASR-style -> bullets | `10.80 / 2.44 / 8.60` -> **`11.02 / 2.32 / 8.80`** | `25.77` -> **`25.96`** | `47.8%` -> **`17.25%`** | `6.1%` -> `21.14%` |
| A. Title + article, 512 tok | `19.46 / 7.39 / 17.69` -> `14.73 / 4.89 / 13.20` | `24.43` -> `23.23` | `12.6%` -> `14.40%` | `0.5%` -> `3.83%` |

- **Findings:**
  1. **Removing the title from training broke the opening-copy shortcut:** opening-sentence copying dropped from `55.5%` to `19.95%` (clean) and from `45.6%` to `15.32%` (ASR-style), while ROUGE-1 nudged up across all title-free conditions (`11.32 -> 11.75`, `10.87 -> 11.05`, `10.80 -> 11.02`, best single bullet `13.44 -> 13.76`).
  2. **More abstraction means more entity risk:** unsupported-entity summaries rose from `1.5%` to `4.23%` (clean) and `10.17%` (ASR-style), still well below human references (`20.9%`), because the model is no longer copying the lead verbatim.
  3. **mBART-50's capacity ceiling remains:** title-free ROUGE-1 (`11.75`) still trails Lead-1 (`12.52`) and Oromo-pretrained models such as AfriTeVa V2 Large (`22.1`), confirming that mBART-50's lack of Oromo pretraining (and 2.79 tokens/word fertility) is the remaining bottleneck.
  4. **Manual 50-row faithfulness audit (`mbart_title_free_audit_sheet.csv`):** Across the stratified 50-row sample (`25` flagged by the entity metric + `25` unflagged), `12` (`24%`) are `faithful`, `8` (`16%`) have `minor_distortion` (spelling/number slips on source entities), and `30` (`60%`) have `hallucinated_entity` — predominantly injecting high-frequency `XL-Sum` training priors (`"Ministirri Muummee Abiy Ahimad"`, `"Pirezidantiin Itoophiyaa"`) into unrelated articles. The automated entity metric caught `21/25` (`84%`) precision on its flagged half, while `9/25` (`36%`) of unflagged rows still contained hallucinations missed by 5-char prefix matching.
- **Decision:** Adopt `mbart_title_free_om` (`19`) for broadcast/title-free summarization research (it removes the `55.5%` lead-copy shortcut and improves every title-free ROUGE-1 score), while keeping the `11.75` vs. `12.52` Lead-1 gap explicitly documented. Next summarization step is evaluating an Oromo-pretrained backbone (e.g., AfriTeVa V2).

---

## Decision 19: Title-Free AfriTeVa V2 Base LoRA (`20_afriteva_title_free`) — `15.01` ROUGE-1, Beats Lead-1/Lead-2
- **Setup:** Trained `castorini/afriteva_v2_base` (428M, Oromo-pretrained) with LoRA (`r=16`, `alpha=32`, T5 attention projections `q, k, v, o`) on the exact same title-free `XL-Sum` Oromo 50/50 clean + ASR-style split (`n=6,062` train, `757` val; `fp32` on T4, `3,739.7 s`; best checkpoint at step `760`, val ROUGE-L `11.77`). Evaluated on the full `XL-Sum` test split (`n=757`). Adapter: [afriteva_title_free_om](../artifacts/models/afriteva_title_free_om/), results: [afriteva_title_free_eval_results.json](../artifacts/metrics/afriteva/afriteva_title_free_eval_results.json), audit sheet: [afriteva_title_free_audit_sheet.csv](../artifacts/metrics/afriteva/afriteva_title_free_audit_sheet.csv).

| `XL-Sum` test (`n=757`) | mBART `19` (R1 / R2 / RL) | **AfriTeVa `20` (R1 / R2 / RL)** | chrF++ (`19` -> `20`) | Copies opening (`19` -> `20`) | Unsupported entity (`19` -> `20`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| B. Article only, 512 tok | `11.75 / 3.07 / 10.18` | **`15.01 / 5.13 / 13.22`** | `21.49` -> **`24.05`** | `19.95%` -> **`3.43%`** | `4.23%` -> `14.27%` |
| C. Article only, 1,024 tok | `11.40 / 3.01 / 9.94` | **`14.93 / 5.33 / 13.25`** | `21.43` -> **`24.03`** | `15.59%` -> **`2.77%`** | `6.08%` -> `14.27%` |
| D. ASR-style, 512 tok | `11.05 / 2.62 / 9.54` | **`13.97 / 4.68 / 12.49`** | `20.87` -> **`22.87`** | `15.32%` -> **`3.43%`** | `10.17%` -> `18.23%` |
| E. ASR-style -> bullets | `11.02 / 2.32 / 8.80` | **`13.81 / 4.41 / 11.77`** | `25.96` -> **`27.05`** | `17.25%` -> **`3.29%`** | `21.14%` -> `31.18%` |
| A. Title + article, 512 tok | `14.73 / 4.89 / 13.20` | `19.11 / 7.42 / 17.08` | `23.23` -> `25.94` | `14.40%` -> `1.72%` | `3.83%` -> `11.89%` |

- **Findings:**
  1. **Oromo pretraining breaks the Lead-1/Lead-2 ceiling:** Article-only ROUGE-1 jumps **`+3.26`** (`11.75 -> 15.01`), ROUGE-2 jumps `+67%` (`3.07 -> 5.13`), and ASR-style bullets reach `13.81` ROUGE-1 / `27.05` chrF++ (best single bullet `16.06`), beating both `Lead-1` (`12.52`) and `Lead-2` (`13.62`).
  2. **Virtually eliminates lead-copying:** Opening-sentence copying drops to **`3.29%–3.43%`** across all title-free conditions (vs. `55.5%` for `08` and `19.95%` for `19`), and AfriTeVa's Oromo-pretrained tokenizer reduces chunked windows per article from `2.61` to `1.97`.
  3. **Entity hallucination remains a trade-off:** More aggressive abstraction raises unsupported-entity flags (`14.27%` clean, `31.18%` bullets), and inspection of `afriteva_title_free_audit_sheet.csv` still shows occasional `XL-Sum` entity-prior injections (e.g., `"Ministirri Muummee Itoophiyaa Abiy Ahimad"`).
- **Decision:** Keep `mBART-50` (`mbart_title_free_om`) as the assignment-required production summarizer (`REQUIREMENTS.md`), and report `afriteva_title_free_om` (`20`) as the strongest title-free research architecture (`15.01` ROUGE-1), proving that Oromo pretraining was the primary bottleneck in Stage 2.
