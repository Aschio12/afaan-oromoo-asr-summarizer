# Afaan Oromoo Summarization (Stage 2) Analysis: Results, Assumptions & Bottlenecks

> [!NOTE]
> **Scope & Epistemic Standard:** Analysis of everything run so far on the `mBART-50` summarizer (notebooks `06`–`10`). No model was retrained or re-run for this report. Model scores come from saved artifacts in [`artifacts/metrics/mbart/`](../artifacts/metrics/mbart/) and [`artifacts/metrics/cascade/audit_report.json`](../artifacts/metrics/cascade/audit_report.json). New numbers (baselines, truncation, reference faithfulness) were computed locally on the official `XL-Sum v2.0` Oromo files with the same normalizers and the same `rouge_score` package used in the notebooks; they are saved in [`summarization_data_audit.json`](../artifacts/metrics/mbart/summarization_data_audit.json). Each claim is marked **measured**, **published** or **untested**.

---

## 1. What We Built

`Transcript -> normalize_qubee_text / normalize_qubee_asr -> mBART-50 + LoRA -> one-sentence summary`

| Item | Value |
| :--- | :--- |
| Base model | `facebook/mbart-large-50-many-to-many-mmt` (~610M params) |
| Language token | `sw_KE` (Swahili proxy; mBART-50 has no Oromo code) |
| Adapter | LoRA `r=16`, `alpha=32`, `dropout=0.05`, attention only (`q/k/v/out_proj`) |
| Data | `csebuetnlp/xlsum` `oromo`: `6,063` train / `757` val / `757` test BBC Afaan Oromoo articles; no split overlap (verified in notebook `10`) |
| Input | `title + ". " + article`, truncated to `512` tokens |
| Training (`08`) | 4 epochs, `lr=5e-4`, effective batch 32, 50% clean / 50% ASR-style (lowercase, no punctuation) inputs; best epoch picked on 200 val rows by ROUGE-L |
| Decoding | `08` default `num_beams=2`; adopted "guarded" decoding `num_beams=4, no_repeat_ngram_size=3, repetition_penalty=1.2` (Decision 09) |

## 2. Experiments Run

| Notebook | What | Key measured result | Decision |
| :--- | :--- | :--- | :--- |
| `06_summarization_eda_prep` | Data audit | XL-Sum Oromo sizes, mBART has no Oromo token | Use `sw_KE` proxy |
| `07_mbart_baseline` | Zero-shot mBART-50 | ROUGE-1 `0.55` clean / `0.50` ASR-style: unusable | Fine-tune |
| `08_mbart_lora_finetune` | LoRA, 50/50 clean+ASR | ROUGE-1 `18.04` clean / `16.83` ASR-style (`beams=2`) | Decision 07: lock as default |
| `09_error_and_cascade_audit` | Decoding ablation + simulated Whisper noise | Guarded decoding: ASR-style ROUGE-1 `16.95 -> 18.46`, repeated 3-grams `13.21% -> 0.26%`; simulated noise costs `-1.97` ROUGE-1 | Decision 09: adopt guarded decoding |
| `10_mbart_noise_aware` | 1/3 clean + 1/3 ASR + 1/3 calibrated noise | ROUGE-1 `+0.42` clean / `+0.75` ASR-style, but "ungrounded entity" `12% -> 20–26%` | Decision 10: keep `08` |

## 3. Findings

### 3.1 The title alone beats every model (measured)

![Summarizer vs baselines](figures/summarization/fig1_summarizer_vs_baselines.png)

- Copying the **article title** as the summary scores **ROUGE-1 `24.23`** / ROUGE-2 `10.21` / ROUGE-L `22.15` on the test set. Our best default model (`08`, guarded) scores `19.44` / `7.38` / `17.66`, even though **the title is part of its input**.
- The model does beat lead-sentence copying (`12.52` for the first sentence, `13.62` for the first two), so it learned more than "copy the opening".
- Our `19.44` is numerically on par with the published mT5 result (`18.70`, **published**), but that model saw **text only**. Our model also received the title, so the comparison favours us and is not like-for-like.
- **Why it matters for the product:** a radio broadcast has no title. Our test score therefore probably overstates real performance. The size of that gap is **untested** (the model has never been evaluated without the title).

### 3.2 The model reads only ~60% of each article (measured)

![Input truncation](figures/summarization/fig2_input_truncation.png)

- The mBART-50 tokenizer splits Oromo into **`2.79` tokens per word**, so a median test article (`311` words) is `876` tokens.
- **`86.1%`** of test articles exceed our `512`-token limit; on average the model sees **60%** of an article. Raising the limit to mBART's maximum of `1024` would raise that to **88%**, with `40.4%` of articles still cut.
- The training set has the same profile (`86.5%` over 512), so the model was also trained on cut-off articles.
- A spoken broadcast transcript of a few minutes will be longer than these articles, so it needs chunking or a longer limit.

### 3.3 The hallucination metric mostly measures abstractiveness (measured)

![Faithfulness vs references](figures/summarization/fig3_faithfulness_vs_references.png)

- The "ungrounded entity" metric (notebook `09`) flags a **summary** if it contains **at least one** capitalized word longer than 3 letters (not sentence-initial) that does not appear verbatim in the article. It is a per-summary rate, not a per-name rate.
- Applied to the **human-written reference summaries**, it flags **`58.4%`** of them (`41.7%` even when a 5-letter prefix match is allowed to absorb Oromo suffixes like `Itoophiyaa -> Itoophiyaan`). References contain on average **`42.8%`** words absent from the article.
- So the metric cannot separate a real hallucination from (a) an inflected form of a name that is in the article or (b) legitimate abstractive wording, which is what the references do.
- Decision 10 rejected the noise-aware model mainly because this metric rose `12% -> 20–26%`. That rise may be real hallucination, or the model becoming more abstractive like the references. **The rejection rests on a weak metric and should be re-checked** with a manual audit of flagged cases before being cited as a finding in the paper.
- Lead copying is the mirror image: **`55.2%`** of our summaries take >80% of their words from the first 300 characters, versus **`0.8%`** of references. Our model is far more extractive than its targets.

### 3.4 Decoding fixed repetition for free; noisy-input comparison is not valid (measured)

![Robustness and decoding](figures/summarization/fig4_robustness_and_decoding.png)

- Guarded decoding is a clear, no-cost win on model `08` (ASR-style input): ROUGE-1 `+1.51`, chrF++ `+0.77`, repeated 3-grams `13.21% -> 0.26%`.
- Going from clean text to ASR-style text costs about `1` ROUGE-1 point; simulated Whisper errors cost about `3` points in total.
- **Comparability error:** the "simulated Whisper noise" scores for `08` (`16.49`) and `10` (`16.19`) come from **two different noise generators** (notebook `09`'s generator vs notebook `10`'s calibrated generator at `28.4%` WER / `4.6%` CER). They cannot be compared directly. Only the clean and ASR-style rows are like-for-like between `08` and `10`.

### 3.5 The training targets are single sentences, not bullets (measured)

![Summary shape](figures/summarization/fig5_summary_shape.png)

- **`88.0%`** of reference summaries are one sentence (median `19` words, mean `1.13` sentences). The model learned to write one sentence, which matches the saved samples (10–20 words).
- The project promises a "concise bulleted summary". With this data, "sentence-to-bullet formatting" (Decision 07) produces one bullet. Multiple bullets need a different method (for example, summarizing transcript chunks separately) or different training data.

## 4. Assumptions Audit

| # | Assumption we made | Status | Evidence |
| :--- | :--- | :--- | :--- |
| 1 | 512 input tokens are enough | **Refuted** | 86% of articles truncated; 40% of content unseen on average (3.2) |
| 2 | Including the title in the input is harmless | **Risky** | Title alone scores 24.23 ROUGE-1; broadcasts have no title (3.1) |
| 3 | "Ungrounded capitalized word" measures hallucination | **Weak** | Human references fail it 58% of the time (3.3) |
| 4 | Our score is on par with published work | **Partly** | Numerically yes, but we gave the model extra input (title) (3.1) |
| 5 | Sentence-to-bullet formatting yields a bulleted summary | **Refuted** | 88% of targets are one sentence (3.5) |
| 6 | `08` vs `10` on noisy input is a fair comparison | **Refuted** | Different noise generators (3.4) |
| 7 | `normalize_qubee_asr` simulates Whisper output | **Refuted earlier** | Decision 09: real-like noise costs another ~2 ROUGE-1 |
| 8 | XL-Sum news articles stand in for broadcast transcripts | **Untested** | Different register (written vs spoken), length, no title |
| 9 | `sw_KE` is a good proxy language token | **Untested** | No ablation against other tokens |
| 10 | Attention-only LoRA (`r=16`) has enough capacity | **Untested** | No capacity ablation |
| 11 | 200 validation rows are enough to pick the best epoch | **Minor risk** | Full validation set is 757 rows |

## 5. Bottlenecks, Ranked

1. **Task mismatch (data).** The training data teaches "one-sentence summary of a written BBC article with its headline". The product needs "bulleted summary of a spoken broadcast with no headline". This limits the demo more than any ROUGE point.
2. **Input truncation.** The model never sees ~40% of a typical article, and broadcasts will be longer still.
3. **Evaluation blind spots.**
   - Only 10 of 757 test predictions were saved, so no per-article error analysis is possible.
   - The hallucination metric is weak.
   - No title-free evaluation exists.
   - No evaluation on real broadcast audio.
4. **Upstream ASR noise.** It costs about 3 ROUGE-1 points in simulation. Real broadcast audio is **untested**.
5. **Model choices** (proxy token, LoRA capacity). Effects are unknown, and likely smaller than items 1–3.

## 6. Limits of This Analysis

- ROUGE is computed with `rouge_score`'s default tokenizer, the same one used in the notebooks. It splits on the Oromo apostrophe (`ka'uun -> ka uun`), so absolute numbers differ slightly from the official multilingual XL-Sum scorer. All comparisons inside this report use the same scorer.
- The token counts use the mBART-50 SentencePiece model directly (+2 special tokens). They match the tokenizer used in training to within a token or two.
- Model-side diagnostics in sections 3–5 (lead copying, ungrounded rate) are taken from the saved audit JSONs, because full predictions of notebooks 08–10 were not persisted. Notebook 16 (section 7) saves all predictions.

## 7. Follow-Up: Honest Evaluation (`16_summarizer_honest_eval`, Decision 15)

The open questions above were measured on the full test split (`n=757`) with the shipped pipeline code, and every prediction was saved ([honest_eval_predictions.csv](../artifacts/metrics/mbart/honest_eval_predictions.csv)).

| Question | Answer (measured) |
| :--- | :--- |
| How much of the `19.44` came from the title? (3.1) | About 40% of it (19.46 → 11.32). Same model, article only: **ROUGE-1 `11.32`**, below Lead-1 (`12.52`) and published article-only models (`18.5`–`22.1`). |
| Does reading more of the article help? (3.2) | No. 1,024 tokens: `11.35` vs `11.32` at 512. |
| What does the model do without the title? | It copies: `55.5%` of summaries take >80% of their words from the first 300 characters (references: `0%`). |
| Is the hallucination metric fixed? (3.3) | The new entity metric flags `20.9%` of references (old: `58%`) and `0.5`–`6.1%` of model summaries. |
| Do bullets work? (3.5) | `2.61` bullets per article; same ROUGE-1 as a single summary (`10.80` vs `10.87`), best chrF++ (`25.77`). |
| Should the noise-aware `10` replace `08`? | No: `+0.51` ROUGE-1 with the title, but more unsupported names (`2.6%` vs `0.5%`). |

![Fair comparison](figures/summarization/fig6_fair_comparison.png)
![Title dependence](figures/summarization/fig7_title_dependence.png)
![Bullets and faithfulness](figures/summarization/fig8_bullets_and_faithfulness.png)

**Updated bottleneck ranking:** task mismatch (title dependence) was confirmed as bottleneck 1 and tested directly in Notebook 19 (Section 8). Figures are regenerated with `python scripts/summarization_figures.py`.

---

## 8. Follow-Up: Title-Free Retraining (`19_mbart_title_free`, Decision 18)

Retraining mBART-50 LoRA strictly without titles on a 50/50 clean-Qubee + ASR-style mix (`artifacts/models/mbart_title_free_om`, evaluated on full `XL-Sum` test `n=757` in [mbart_title_free_eval_results.json](../artifacts/metrics/mbart/mbart_title_free_eval_results.json)) yields:

| Condition (`XL-Sum` test, `n=757`) | `08` (title-trained) R1 / RL | `19` (title-free) R1 / RL | Lead-copy (`08` -> `19`) | Unsupported entity (`08` -> `19`) |
| :--- | :--- | :--- | :--- | :--- |
| B. Article only, 512 tok | `11.32 / 9.74` | **`11.75 / 10.18`** | `55.5%` -> **`19.95%`** | `1.5%` -> `4.23%` |
| C. Article only, 1,024 tok | `11.35 / 9.77` | `11.40 / 9.94` | `52.1%` -> `15.59%` | `1.6%` -> `6.08%` |
| D. ASR-style, 512 tok | `10.87 / 9.37` | **`11.05 / 9.54`** | `45.6%` -> **`15.32%`** | `2.6%` -> `10.17%` |
| E. ASR-style -> bullets | `10.80 / 8.60` (`chrF++` `25.77`) | **`11.02 / 8.80`** (`chrF++` **`25.96`**) | `47.8%` -> **`17.25%`** | `6.1%` -> `21.14%` |

- **What changed:** Lead-opening copying dropped by roughly two-thirds (`55.5% -> 19.95%` clean; `45.6% -> 15.32%` ASR-style), and all title-free conditions improved slightly on ROUGE-1 (best single bullet `13.44 -> 13.76`).
- **What did not change:** ROUGE-1 (`11.75`) still trails Lead-1 (`12.52`) and Oromo-pretrained models (`18.5`–`22.1`), showing that mBART-50's lack of Oromo pretraining (and 512-token context) is the remaining ceiling.
- **Manual 50-row audit ([mbart_title_free_audit_sheet.csv](../artifacts/metrics/mbart/mbart_title_free_audit_sheet.csv)):** `12` `faithful` (`24%`), `8` `minor_distortion` (`16%`), `30` `hallucinated_entity` (`60%`; `21/25` flagged, `9/25` unflagged). When mBART-50 stops copying the opening sentence, it frequently falls back to high-frequency `XL-Sum` priors (`"Ministirri Muummee Abiy Ahimad"`, `"Pirezidantiin Itoophiyaa"`), reinforcing the case for testing an Oromo-pretrained summarizer (AfriTeVa V2).

---

## 9. Follow-Up: Oromo-Pretrained Backbone — AfriTeVa V2 Base (`20_afriteva_title_free`, Decision 19)

Training `castorini/afriteva_v2_base` (428M) with LoRA under the exact same title-free 50/50 protocol ([afriteva_title_free_eval_results.json](../artifacts/metrics/afriteva/afriteva_title_free_eval_results.json)):

| Condition (`XL-Sum` test, `n=757`) | mBART `19` (R1 / RL) | **AfriTeVa `20` (R1 / RL)** | Lead-copy (`19` -> `20`) | Unsupported entity (`19` -> `20`) |
| :--- | :--- | :--- | :--- | :--- |
| B. Article only, 512 tok | `11.75 / 10.18` | **`15.01 / 13.22`** | `19.95%` -> **`3.43%`** | `4.23%` -> `14.27%` |
| C. Article only, 1,024 tok | `11.40 / 9.94` | **`14.93 / 13.25`** | `15.59%` -> **`2.77%`** | `6.08%` -> `14.27%` |
| D. ASR-style, 512 tok | `11.05 / 9.54` | **`13.97 / 12.49`** | `15.32%` -> **`3.43%`** | `10.17%` -> `18.23%` |
| E. ASR-style -> bullets | `11.02 / 8.80` (`chrF++` `25.96`) | **`13.81 / 11.77`** (`chrF++` **`27.05`**) | `17.25%` -> **`3.29%`** | `21.14%` -> `31.18%` |

- **Result:** Switching to an Oromo-pretrained backbone lifts title-free ROUGE-1 by **`+3.26`** (`11.75 -> 15.01`), beats `Lead-1` (`12.52`) and `Lead-2` (`13.62`), cuts opening-sentence copying to **`3.43%`**, and reduces windows/article from `2.61` to `1.97`, at the cost of higher unsupported-entity flags (`14.27%` clean / `31.18%` bullets).
