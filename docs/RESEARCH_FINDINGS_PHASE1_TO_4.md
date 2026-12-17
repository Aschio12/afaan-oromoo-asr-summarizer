# Research Findings Summary (Phases 1–4): Afaan Oromoo Summarization Hallucinations

**Scope:** Controlled experiments on `artifacts/models/afriteva_title_free_om` (`castorini/afriteva_v2_base` + LoRA) evaluated on 200 title-free `XL-Sum` (`oromo:validation`) articles in `research/phase1-diverse-decoding`.

---

## 1. Phase 1 — Diverse Beam Search & Failure Audit
- **Experiment (`artifacts/metrics/phase1_diverse`):** 2×2 comparison of `standard_4beam` vs. `diverse_4beam` (`transformers-community/group-beam-search`, `diversity_penalty=0.5`) × `entity_guard` OFF/ON at `window_tokens=180`.
- **Key results:**
  - `standard_4beam_guard_on` improved ROUGE-1 (`12.74 → 12.97`), entity precision (`90.94% → 92.62%`), and unsupported-entity docs (`33.0% → 29.5%`) with zero speed penalty (`1.27 s/doc`). However, person/title priors remained at `82.0%` of docs (`459` hits) because all 4 standard beams shared the same hallucinated prefix.
  - `diverse_4beam` degraded ROUGE-1 (`12.74 → 2.81` OFF / `7.89` ON) and entity precision (`90.94% → 27.76%` / `54.23%`) at `3×` latency (`3.90 s/doc`), causing topic drift and memorized `XL-Sum` article collapse.

---

## 2. Phase 2 & 2.1 — Source-Gated Entity Suppression & Generic Prior Audit
- **Experiment (`artifacts/metrics/phase2_suppression`):** Added `SourceGatedEntityLogitsProcessor` (continuation-aware, phrase-level trie suppression of unsupported person/title priors using 5-letter prefix matching + contextual `"MM Abiy"` handling) on top of `standard_4beam_guard_on` at `window_tokens=180`.
- **Key results:**
  - Person/title priors dropped **93.0%** (`459 → 32` hits; `82.0% → 11.5%` docs).
  - Unsupported entities dropped **70.9%** (`117 → 34`; `29.5% → 14.0%` docs), entity precision rose (`92.62% → 97.58%`), and ROUGE-1 rose (`12.97 → 13.30`) at `+0.04 s/doc`.
  - **Generic prior shift (Phase 2.1 audit):** Blocking `Ministirri`/`Pirezidaantiin` shifted sentence-initial slots to `Manni ...` (`16 → 318` sentences; `199` genuinely unsupported, `51` `mana → Manni` metric false positives, `68` exact matches) and `Itoophiyaa ...` (`15 → 163` sentences; `85` unsupported).

---

## 3. Root-Cause Investigation (`XL-Sum` Data & Training Pipeline)
- **Dataset & truncation mismatch (`757` validation rows + `summarization_data_audit.json`):**
  - `88.0%` of `XL-Sum` Oromo references are 1-sentence news leads (`19` words median) opening with `ministirri`, `naannoo`, `manni`, `mootummaan`, `pirezidaantiin`, `itoophiyaatti`.
  - `24.3%` (`184/757`) of reference summaries contain named entities absent from the full title-free `text`, rising to **`32.5%` (`246/757`)** under `MAX_INPUT_TOKENS = 512` truncation (which drops `48.7%` of training tokens on average).
  - Cross-entropy training on ungrounded targets forces the decoder to memorize unconditional `XL-Sum` subject-opening priors.

---

## 4. Phase 3 — Context & Chunking Alignment
- **Experiment (`artifacts/metrics/phase3_context`):** Compared `A` (`180` + anchor), `B` (`400` + anchor), `C` (`400` no anchor), and `D` (`512` single-pass) with `source_entity_suppression=False`, reporting both original and `canonical_equiv=True` corrected metrics.
- **Key results:**
  - `A → D` improved ROUGE-1 (`12.97 → 15.94`, `+2.97`), cut doc-level 3-gram repetition (`88.5% → 0.0%`), cut corrected unsupported entities (`112 → 28`), and ran `3.9×` faster (`1.280 → 0.328 s/doc`).
  - `B` vs. `C` confirmed `_lead_anchor` added `+15.0 pp` cross-bullet repetition (`39.0%` vs. `24.0%`).
  - **Crucial finding:** Even with zero chunking (`D_single_pass_512`), **`64.5%` of documents (`212` corrected hits)** still hallucinate person/title priors — proving that the `[Title] [Entity]` bias is learned in the model weights, not caused solely by `180`-token chunking.

---

## 5. Phase 4 — Single-Pass 512 vs. 1024-Token Context
- **Experiment (`artifacts/metrics/phase4_1024`):** Compared `A_single_pass_512` vs. `B_single_pass_1024` on the same 200 validation articles (`132` >512 tokens, `39` >1024 tokens; `122/132` over-512 outputs changed) with identical decoding, entity guard, and post-processing.
- **Key results:**
  - **ROUGE:** Slightly lower at `1024` (`15.94 / 5.24 / 13.74` → `15.77 / 5.16 / 13.59`).
  - **Faithfulness:** Corrected entity precision nudged up (`92.37% → 93.66%`, unsupported `28 → 23`), **but** corrected person/title priors stayed virtually unchanged (`212` / `64.5%` docs → `209` / `66.5%` docs) and paired improvements vs. regressions were nearly balanced (`21` vs. `19`). Paired inspection showed `1024` swapping one fabricated leader for another (Docs 98, 181) or introducing `Abiy Ahimad` where `512` did not (Docs 106, 137, 163).
  - **Cost:** `+51.5%` latency (`0.379 → 0.574 s/doc`) and `+40.4%` peak GPU memory (`3086.6 → 4335.1 MB`).
- **Conclusion:** Because `afriteva_title_free_om` was fine-tuned with `MAX_INPUT_TOKENS = 512` on ungrounded `XL-Sum` targets, extending inference context to `1024` tokens does not fix the learned `[Title] [Entity]` prior bias.
