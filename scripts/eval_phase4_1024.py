"""Research Phase 4 — Single-Pass 512 vs. 1024-Token Context Evaluation on XL-Sum Oromo validation.

Controlled comparison with identical model, decoding, entity guard, and post-processing:
- A_single_pass_512:  max_input_tokens=512
- B_single_pass_1024: max_input_tokens=1024
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_phase2_controlled import load_static_xlsum_validation
from scripts.eval_phase3_context import (
    FIXED_DECODING_KWARGS,
    _generic_subject_metrics,
    _source_overlap_5char_pct,
)
from scripts.eval_summarization_guard import compute_rouge
from src.pipeline import (
    MBART_GEN_KWARGS,
    _tidy_bullet,
    dedupe_bullets,
    load_summarizer,
    summarize_texts,
)
from src.summary_metrics import (
    entity_precision_source,
    person_title_hallucination_rate,
    repeat_3gram_pct,
    ungrounded_person_title_priors,
    unsupported_entities,
)

PHASE4_CONFIGS: dict[str, dict] = {
    "A_single_pass_512": {"max_input_tokens": 512},
    "B_single_pass_1024": {"max_input_tokens": 1024},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 single-pass 512 vs 1024 evaluation.")
    parser.add_argument("--adapter-dir", type=Path, default=Path("artifacts/models/afriteva_title_free_om"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/data/phase1_diverse/xlsum_oromo_validation.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/metrics/phase4_1024"))
    args = parser.parse_args()

    ids, sources, refs = load_static_xlsum_validation(args.data, max_samples=args.max_samples)
    if not sources:
        raise SystemExit(f"No evaluation rows found in {args.data}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_summarizer(args.adapter_dir, device=args.device)

    tok_lens = [len(tokenizer(s, add_special_tokens=True)["input_ids"]) for s in sources]
    config_payload = {
        "adapter_dir": str(args.adapter_dir),
        "data_path": str(args.data),
        "n_docs": len(sources),
        "batch_size": args.batch_size,
        "tokenizer_model_max_length": getattr(tokenizer, "model_max_length", None),
        "docs_over_512_tokens": sum(1 for l in tok_lens if l > 512),
        "docs_over_1024_tokens": sum(1 for l in tok_lens if l > 1024),
        "mbart_gen_kwargs": MBART_GEN_KWARGS,
        "fixed_decoding_kwargs": FIXED_DECODING_KWARGS,
        "configs": PHASE4_CONFIGS,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    metric_rows: list[dict] = []
    preds_by_cfg: dict[str, list[str]] = {}

    for cfg_name, cfg in PHASE4_CONFIGS.items():
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        raw_sums = summarize_texts(
            sources,
            tokenizer,
            model,
            batch_size=args.batch_size,
            max_input_tokens=cfg["max_input_tokens"],
            **FIXED_DECODING_KWARGS,
        )
        bullets_per_doc = [dedupe_bullets([_tidy_bullet(s)]) for s in raw_sums]
        elapsed = time.time() - t0
        peak_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if args.device == "cuda" and torch.cuda.is_available()
            else None
        )

        preds = [" ".join(b) for b in bullets_per_doc]
        preds_by_cfg[cfg_name] = preds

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
                "max_input_tokens": cfg["max_input_tokens"],
                "n_docs": len(sources),
                "total_s": round(elapsed, 2),
                "s_per_doc": round(elapsed / max(1, len(sources)), 3),
                "peak_gpu_mb": peak_mb,
                "mean_words": round(sum(len(p.split()) for p in preds) / max(1, len(preds)), 1),
                "mean_source_overlap_5char_pct": _source_overlap_5char_pct(sources, preds, canonical_equiv=False),
                "corrected_mean_source_overlap_5char_pct": _source_overlap_5char_pct(sources, preds, canonical_equiv=True),
                "repeat_3gram_pct": repeat_3gram_pct(preds),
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

    fieldnames = ["id", "src_tokens", "reference", "source"]
    for cfg_name in PHASE4_CONFIGS:
        fieldnames.extend([cfg_name, f"{cfg_name}_unsupported", f"{cfg_name}_priors"])

    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, doc_id in enumerate(ids):
            row = {"id": doc_id, "src_tokens": tok_lens[idx], "reference": refs[idx], "source": sources[idx]}
            for cfg_name in PHASE4_CONFIGS:
                pred = preds_by_cfg[cfg_name][idx]
                _, bad = unsupported_entities(sources[idx], pred, canonical_equiv=True)
                pri = ungrounded_person_title_priors(sources[idx], pred, canonical_equiv=True)
                row[cfg_name] = pred
                row[f"{cfg_name}_unsupported"] = "; ".join(bad)
                row[f"{cfg_name}_priors"] = "; ".join(pri)
            writer.writerow(row)

    print(json.dumps(metric_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
