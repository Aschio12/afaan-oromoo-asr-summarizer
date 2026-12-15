# Group 07 — Engineering Strategy and Project Direction

**Project:** Speech-to-Text & Automatic Transcript Summarizer for Afaan Oromoo Broadcasts

This document aligns **academic delivery** (what the assignment requires us to implement and demonstrate) with our **engineering objective** (building a complete, meaning-preserving audio-to-summary system).

---

## 1. Academic Deliverables (Required)

According to [REQUIREMENTS.md](REQUIREMENTS.md), the project must cover:

| Area | Required Deliverable |
| :--- | :--- |
| Data collection | Afaan Oromoo audio and text datasets, including relevant broadcast material |
| Normalization | Latin Qubee normalization and audio preprocessing |
| Tokenization | A custom BPE/WordPiece tokenizer or vocabulary adaptation, with tokenizer comparison |
| Model fine-tuning | Fine-tuned Whisper for ASR and mBART for summarization |
| Evaluation | WER, CER, ROUGE, BLEU, chrF++ and qualitative morphological error analysis |
| Deployment | A functional Streamlit application |

The final demonstration must show:
- Raw text compared with normalized Qubee text.
- Custom tokenizer splits compared with pretrained tokenizers.
- TensorBoard training and validation curves.
- Quantitative metrics and qualitative error analysis.
- A live application that accepts audio, generates a transcript, and produces a concise bulleted summary.

> [!NOTE]
> **Tokenizer Distinction:** Our custom Afaan Oromoo BPE tokenizer (`artifacts/tokenizers/`) is an **analysis and comparison deliverable** (measuring subword fertility against Whisper and mBART). The fine-tuned models continue using Whisper's and mBART-50's pretrained vocabularies; we must explain this distinction clearly rather than implying the custom tokenizer was integrated into the pretrained models.

---

## 2. Engineering Objective

**Given an Afaan Oromoo broadcast, produce an accurate transcript that preserves the speaker's intended meaning, then generate a concise and faithful bulleted summary from that transcript.**

Pipeline:

`Audio -> Audio preprocessing -> Whisper transcription -> Qubee normalization -> mBART summarization -> Bulleted summary`

Each component has a distinct responsibility:
- **Whisper:** Recognize what the speaker actually said.
- **Normalization:** Standardize the transcript without altering meaning.
- **mBART:** Identify and preserve the important information when generating the summary.

---

## 3. Guiding Engineering Principle

**Optimize the complete system for its final objective, identify the most consequential bottlenecks through evaluation, and improve them based on evidence.**

1. Start with the desired outcome: a faithful summary of an Afaan Oromoo broadcast.
2. Evaluate each component to understand where information is being lost.
3. Identify the errors with the greatest impact on the final output.
4. Improve the component responsible for those errors.
5. Evaluate whether the improvement actually benefits the complete pipeline.

Do not optimize WER, ROUGE, or any other metric in isolation — use them as diagnostics while keeping **meaning preservation** as the ultimate objective.

---

## 4. Engineering Priorities

### Priority 1 — Improve Whisper Transcription Quality (Primary Focus)
Our `Sagalee test` audit ([audit_report.json](../artifacts/metrics/cascade/audit_report.json)) identified:
- `81.9%` of ASR errors are substitutions (`2,942` of `3,591` errors).
- `30.4%` (`485`) of 1-to-1 substitutions involve Oromo vowel-length distinctions.
- Negation-prefix deletion (`hin-`, e.g. `hintaane -> taane`, `hinjiru -> jiru`) reverses sentence polarity.
- Other issues include gemination and morphological errors, plus out-of-domain proper noun errors on `FLEURS` (`68.68%` WER).

Experimental rules for Whisper:
1. **Dev-only tuning:** Use `Sagalee` **development** split (`dev`, `n=2,387`) for all checkpoint, learning-rate, and decoding experiments. Do not tune against `Sagalee test` (`n=1,178`), which was already examined in Decision 09; preserve existing test results for final comparison only.
2. **Language-token hypothesis:** Explicitly test whether `language="so"` (Somali proxy token) introduces Oromo recognition bias (vs. alternatives such as `language=None` / multilingual or other proxy tokens) rather than assuming it explains errors.
3. **Keep `FLEURS` vs. Broadcasts separate:** `FLEURS` (`om_et`) is a parallel read-speech benchmark, not long-form broadcast audio; investigate its high WER (`68.68%`) independently. Use actual BBC/VOA recordings to evaluate long-form transcription, chunking, VAD, and broadcast-domain performance.

### Priority 2 — Improve Transcript Normalization
- Standardize spelling conventions, apostrophes (*hudhaa*), formatting, and safe text inconsistencies.
- **Preserve meaningful Oromo distinctions:** never collapse phonemic vowel length or alter negation prefixes.
- Normalization cannot reconstruct words Whisper failed to recognize.

### Priority 3 — Improve mBART Summarization Quality
- Preserve original meaning, retain names/numbers/facts, avoid unsupported (hallucinated) entities, reduce repetition, and produce concise bulleted summaries.
- Treat noise-aware mBART training (Experiment 1) as a **secondary robustness line of work** — useful for handling imperfect transcripts, but not a substitute for fixing Whisper transcription errors.

### Priority 4 — Evaluate the Complete Pipeline
- Assemble 5–10 real BBC/VOA Afaan Oromoo broadcast clips, each paired with a **human-verified transcript** and an **independently written reference summary**.
- Compare **Oracle** (`Human Transcript -> mBART`) against **Cascade** (`Audio -> Whisper -> mBART`) using **identical summarization settings**.
- Evaluate transcription quality, summary quality, and preservation of important meaning (including entities and negation).

### Priority 5 — Integrate and Deploy the System
- Integrate Whisper and mBART into `src/pipeline.py` and the Streamlit app (`app.py`) once model versions and interfaces are stable, reserving sufficient time for integration, testing, and the live demonstration.

---

## 5. Dataset Limitations

| Dataset | Available Information | Main Purpose |
| :--- | :--- | :--- |
| `turiabu/Sagalee` | Afaan Oromoo audio + transcripts | ASR training and evaluation |
| `google/fleurs` (`om_et`) | Audio + transcripts | Standardized ASR evaluation |
| `csebuetnlp/xlsum` (`oromo`) | Articles + summaries | Summarization training and evaluation |

Because these datasets do not provide matched `(audio, transcript, summary)` triples for the same broadcasts, separate component scores must **not** be presented as proof of end-to-end pipeline accuracy.

---

## 6. Current Best Configuration

| Component | Configuration | Score | Source |
| :--- | :--- | :--- | :--- |
| Whisper ASR | `whisper-small` + LoRA continued `checkpoint-1000` (`artifacts/models/whisper_lora_om_continued`), `language="so"`, `num_beams=4` | `26.54%` WER / `5.75%` CER (`Sagalee dev`, `n=2,387`); seen `25.01%`, unseen `30.73%`. `Sagalee test`: **`23.29%` / `5.13%`** | Decisions 14, 16 |
| mBART summarizer | `mbart_lora_om` (`08`) for title-fed comparison; `mbart_title_free_om` (`19`) for title-free/broadcast use, guarded decoding (required by spec). Research comparison: `afriteva_title_free_om` (`20`) | `08`: `19.46` R1 with title / `11.32` article-only (`55.5%` lead-copy); `19`: `11.75` article-only (`19.95%` lead-copy); `20` AfriTeVa V2: **`15.01`** article-only (`3.43%` lead-copy) | Decisions 15, 18, 19 |

`Sagalee test` was scored once in notebook 17 (Decision 16); it must not be used for further model selection.

---

## 7. Execution Sequence

1. ~~**Finish and evaluate Experiment 1**~~ (`10_mbart_noise_aware.ipynb`) — done, Decision 10.
2. ~~**Fair `Sagalee dev` baseline**~~ (`11_whisper_dev_baseline.ipynb`) — done, Decision 11.
3. ~~**W-Exp 1: beam-search diagnostic**~~ (`12_whisper_beam_eval.ipynb`) — done, Decision 12.
4. ~~**Continued LoRA training**~~ (`15_whisper_lora_continue.ipynb`) — done, Decision 14 (`29.57% -> 26.54%`). Remaining controlled Whisper experiments: **Run controlled Whisper training experiments** using `Sagalee dev` (`language="so"` bias test, LoRA capacity, convergence/LR), evaluated with `num_beams=4`, keeping `FLEURS` and broadcast long-form/VAD evaluations separate.
5. **Establish the broadcast evaluation baseline** (5–10 BBC/VOA clips with human-verified transcripts & independent reference summaries; Oracle vs. Cascade). Deferred until we have extracted more from existing `Sagalee` data.
6. **Validate improvements** on the preserved `Sagalee test` results and the broadcast evaluation set.
7. **Integrate and deploy** the validated models into `src/pipeline.py` and the Streamlit application (`app.py`), alongside all academic deliverables.
8. **Deferred (post-proposal): full fine-tuning of `whisper-small`.** LoRA on attention only (~3.5M trainable params, ~2 epochs) trails published full fine-tunes of the same model: 17.42% WER on 77 h Oromo after 12 epochs ([Research Square 2026, preprint](https://doi.org/10.21203/rs.3.rs-10010573/v1)) and 24.6% on spontaneous WAXAL speech ([WaxalNet 2026](https://arxiv.org/abs/2606.02375)). Published recipes: WaxalNet LR `1e-4`, 500 warm-up, effective batch 32, early stopping (Oromo best at 3,000 steps); Sagalee paper LR `1e-5`, 15 epochs (Whisper-large-v3). Plan: start from the WaxalNet recipe, select on `Sagalee dev`; ~5 epochs (~7,800 steps at effective batch 32), ~9–10 s/step on 2× T4 (extrapolated, not measured) ≈ 20 h GPU, split across 2 Kaggle sessions (12 h limit) with optimizer/scheduler state saved for resume; ~10 GB VRAM per GPU, ~2.9 GB per checkpoint. Measure s/step with a short smoke run first.
9. **Architecture comparison: Meta MMS-1B (`orm` adapter).** Native Oromo adapter, letter-level CTC output, no proxy token. Step 1: zero-shot on `Sagalee dev` (`notebooks/18_mms_zero_shot_eval`) — **done, Decision 17 (`42.74%` WER / `9.19%` CER, `976` vowel-length-only slips)**. Step 2 (optional): adapter-only training (~2.5M params, base frozen; [HF MMS adapter recipe](https://huggingface.co/blog/mms_adapters): LR `1e-3`, a few epochs). Whisper stays the production model (assignment requirement).
10. **Compute plan:** this account's Kaggle GPU quota (reported 6 h allowance, ~17.8 h used, refresh 2026-12-12) may block new GPU jobs; run notebook 18 and the full fine-tune from a teammate's Kaggle account (change the `id` username in `kernel-metadata.json` and attach the needed datasets).
