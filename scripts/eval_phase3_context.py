"""Research Phase 3 — Context & Chunking Alignment Evaluation on XL-Sum Oromo validation.

Compares 4 input strategies with identical model, decoding, and entity-guard settings:
- A_win180_anchor_on:  180-token windows, lead anchor enabled
- B_win400_anchor_on:  400-token windows, lead anchor enabled
- C_win400_anchor_off: 400-token windows, lead anchor disabled
- D_single_pass_512:   Single-pass article input, 512-token limit
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_phase2_controlled import load_static_xlsum_validation
from scripts.eval_summarization_guard import compute_rouge
from src.normalize import normalize_qubee_asr
from src.pipeline import (
    MBART_GEN_KWARGS,
    _tidy_bullet,
    dedupe_bullets,
    load_summarizer,
    summarize_bullets_batch,
    summarize_texts,
)
from src.summary_metrics import (
    _subtoken_in_source,
    bullet_repeat_3gram_pct,
    entity_precision_source,
    person_title_hallucination_rate,
    repeat_3gram_pct,
    ungrounded_person_title_priors,
    unsupported_entities,
)

PHASE3_CONFIGS: dict[str, dict] = {
    "A_win180_anchor_on": {"mode": "chunked", "window_tokens": 180, "anchor_lead_context": True},
    "B_win400_anchor_on": {"mode": "chunked", "window_tokens": 400, "anchor_lead_context": True},
    "C_win400_anchor_off": {"mode": "chunked", "window_tokens": 400, "anchor_lead_context": False},
    "D_single_pass_512": {"mode": "single_pass", "max_input_tokens": 512},
}

FIXED_DECODING_KWARGS: dict = {
    "faithfulness_rerank": True,
    "entity_guard": True,
    "source_entity_suppression": False,
    "diverse_beams": False,
}

_OTHER_GENERIC_SUBJECTS = frozenset(
    {"mootummaan", "dhaabbanni", "dhaabbatni", "naannoo", "ameerikaan", "poolisiin", "biyyattii"}
)


def _source_overlap_5char_pct(sources: list[str], preds: list[str], canonical_equiv: bool = False) -> float:
    scores: list[float] = []
    for src, sm in zip(sources, preds):
        src_toks = set(normalize_qubee_asr(src).split())
        src_pref = {t[:5] for t in src_toks if len(t) >= 5}
        words = [t for t in normalize_qubee_asr(sm).split() if len(t) >= 4]
        if not words:
            scores.append(0.0)
        else:
            matched = sum(1 for w in words if _subtoken_in_source(w, src_toks, src_pref, canonical_equiv=canonical_equiv))
            scores.append(matched / len(words))
    return round(100 * sum(scores) / max(1, len(scores)), 2)


def _generic_subject_metrics(sources: list[str], preds: list[str], canonical_equiv: bool = False) -> dict:
    manni_sents = manni_docs = itoo_sents = itoo_docs = other_sents = 0
    for src, sm in zip(sources, preds):
        src_toks = set(normalize_qubee_asr(src).split())
        src_pref = {t[:5] for t in src_toks if len(t) >= 5}
        doc_m = doc_i = False
        for sent in [s.strip() for s in sm.split(".") if s.strip()]:
            toks = sent.split()
            if not toks:
                continue
            t0 = normalize_qubee_asr(toks[0])
            if not t0:
                continue
            if t0 == "manni" and not _subtoken_in_source("manni", src_toks, src_pref, canonical_equiv=canonical_equiv):
                manni_sents += 1
                doc_m = True
            elif t0.startswith("itoop") and not _subtoken_in_source(t0, src_toks, src_pref, canonical_equiv=canonical_equiv):
                itoo_sents += 1
                doc_i = True
            elif t0 in _OTHER_GENERIC_SUBJECTS and not _subtoken_in_source(t0, src_toks, src_pref, canonical_equiv=canonical_equiv):
                other_sents += 1
        manni_docs += int(doc_m)
        itoo_docs += int(doc_i)
    return {
        "ungrounded_manni_sentences": manni_sents,
        "ungrounded_manni_docs": manni_docs,
        "ungrounded_itoophiyaa_sentences": itoo_sents,
        "ungrounded_itoophiyaa_docs": itoo_docs,
        "ungrounded_other_generic_openings": other_sents,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 context & chunking alignment evaluation.")
    parser.add_argument("--adapter-dir", type=Path, default=Path("artifacts/models/afriteva_title_free_om"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/data/phase1_diverse/xlsum_oromo_validation.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/metrics/phase3_context"))
    args = parser.parse_args()

    ids, sources, refs = load_static_xlsum_validation(args.data, max_samples=args.max_samples)
    if not sources:
        raise SystemExit(f"No evaluation rows found in {args.data}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "adapter_dir": str(args.adapter_dir),
        "data_path": str(args.data),
        "n_docs": len(sources),
        "batch_size": args.batch_size,
        "mbart_gen_kwargs": MBART_GEN_KWARGS,
        "fixed_decoding_kwargs": FIXED_DECODING_KWARGS,
        "configs": PHASE3_CONFIGS,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    tokenizer, model = load_summarizer(args.adapter_dir, device=args.device)
    metric_rows: list[dict] = []
    preds_by_cfg: dict[str, list[str]] = {}
    counts_by_cfg: dict[str, list[tuple[int, int]]] = {}

    for cfg_name, cfg in PHASE3_CONFIGS.items():
        t0 = time.time()
        if cfg["mode"] == "chunked":
            results = summarize_bullets_batch(
                sources,
                tokenizer,
                model,
                max_tokens=cfg["window_tokens"],
                batch_size=args.batch_size,
                anchor_lead_context=cfg["anchor_lead_context"],
                **FIXED_DECODING_KWARGS,
            )
            bullets_per_doc = [b for b, _ in results]
            windows_per_doc = [w for _, w in results]
        else:
            raw_sums = summarize_texts(
                sources,
                tokenizer,
                model,
                batch_size=args.batch_size,
                max_input_tokens=cfg["max_input_tokens"],
                **FIXED_DECODING_KWARGS,
            )
            bullets_per_doc = [dedupe_bullets([_tidy_bullet(s)]) for s in raw_sums]
            windows_per_doc = [[s] for s in sources]
        elapsed = time.time() - t0

        preds = [" ".join(b) for b in bullets_per_doc]
        preds_by_cfg[cfg_name] = preds
        counts_by_cfg[cfg_name] = [(len(w), len(b)) for w, b in zip(windows_per_doc, bullets_per_doc)]

        ent_orig = entity_precision_source(sources, preds, canonical_equiv=False)
        priors_orig = person_title_hallucination_rate(sources, preds, canonical_equiv=False)
        gen_orig = _generic_subject_metrics(sources, preds, canonical_equiv=False)

        ent_corr = {f"corrected_{k}": v for k, v in entity_precision_source(sources, preds, canonical_equiv=True).items()}
        priors_corr = {f"corrected_{k}": v for k, v in person_title_hallucination_rate(sources, preds, canonical_equiv=True).items()}
        gen_corr = {f"corrected_{k}": v for k, v in _generic_subject_metrics(sources, preds, canonical_equiv=True).items()}

        rouge = compute_rouge(refs, preds)

        metric_rows.append(
            {
                "config": cfg_name,
                "n_docs": len(sources),
                "total_s": round(elapsed, 2),
                "s_per_doc": round(elapsed / max(1, len(sources)), 3),
                "mean_words": round(sum(len(p.split()) for p in preds) / max(1, len(preds)), 1),
                "mean_windows": round(sum(len(w) for w in windows_per_doc) / max(1, len(sources)), 2),
                "mean_bullets": round(sum(len(b) for b in bullets_per_doc) / max(1, len(sources)), 2),
                "mean_source_overlap_5char_pct": _source_overlap_5char_pct(sources, preds, canonical_equiv=False),
                "corrected_mean_source_overlap_5char_pct": _source_overlap_5char_pct(sources, preds, canonical_equiv=True),
                "repeat_3gram_pct": repeat_3gram_pct(preds),
                "bullet_repeat_3gram_pct": bullet_repeat_3gram_pct(bullets_per_doc),
                **rouge,
                **ent_orig,
                **priors_orig,
                **gen_orig,
                **ent_corr,
                **priors_corr,
                **gen_corr,
            }
        )

    (args.output_dir / "results.json").write_text(json.dumps(metric_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = ["id", "reference", "source"]
    for cfg_name in PHASE3_CONFIGS:
        fieldnames.extend([cfg_name, f"{cfg_name}_n_windows", f"{cfg_name}_n_bullets", f"{cfg_name}_unsupported", f"{cfg_name}_priors"])

    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, doc_id in enumerate(ids):
            row = {"id": doc_id, "reference": refs[idx], "source": sources[idx]}
            for cfg_name in PHASE3_CONFIGS:
                pred = preds_by_cfg[cfg_name][idx]
                n_win, n_bul = counts_by_cfg[cfg_name][idx]
                _, bad = unsupported_entities(sources[idx], pred)
                pri = ungrounded_person_title_priors(sources[idx], pred)
                row[cfg_name] = pred
                row[f"{cfg_name}_n_windows"] = n_win
                row[f"{cfg_name}_n_bullets"] = n_bul
                row[f"{cfg_name}_unsupported"] = "; ".join(bad)
                row[f"{cfg_name}_priors"] = "; ".join(pri)
            writer.writerow(row)

    print(json.dumps(metric_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
