"""Research Phase 1 — Diverse Decoding 2x2 Evaluation on XL-Sum Oromo validation.

Fixed settings:
- Model: AfriTeVa V2 Base (artifacts/models/afriteva_title_free_om)
- Window size: 180 tokens
- Split: csebuetnlp/xlsum ("oromo", split="validation") — test split untouched
- 2x2 matrix: standard 4-beam vs. genuine diverse 4-beam x entity_guard OFF/ON
- Strict verification: diverse decoding uses pinned revision
  2feaa48c7b74a921ee82201feebea7d5d5e72391 with strict_diverse=True.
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

from src.pipeline import (
    DIVERSE_BEAM_CUSTOM_GENERATE,
    DIVERSE_BEAM_REVISION,
    MBART_GEN_KWARGS,
    load_summarizer,
    summarize_bullets_batch,
)
from src.summary_metrics import (
    entity_precision_source,
    person_title_hallucination_rate,
    ungrounded_person_title_priors,
    unsupported_entities,
)

PHASE1_CONFIGS: dict[str, dict] = {
    "standard_4beam_guard_off": {
        "faithfulness_rerank": False,
        "entity_guard": False,
        "diverse_beams": False,
        "trust_diverse_remote_code": False,
        "strict_diverse": False,
    },
    "standard_4beam_guard_on": {
        "faithfulness_rerank": True,
        "entity_guard": True,
        "diverse_beams": False,
        "trust_diverse_remote_code": False,
        "strict_diverse": False,
    },
    "diverse_4beam_guard_off": {
        "faithfulness_rerank": False,
        "entity_guard": False,
        "diverse_beams": True,
        "trust_diverse_remote_code": True,
        "strict_diverse": True,
    },
    "diverse_4beam_guard_on": {
        "faithfulness_rerank": True,
        "entity_guard": True,
        "diverse_beams": True,
        "trust_diverse_remote_code": True,
        "strict_diverse": True,
    },
}


def compute_rouge(refs: list[str], preds: list[str]) -> dict[str, float]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for ref, pred in zip(refs, preds):
        scores = scorer.score(ref, pred)
        for k in totals:
            totals[k] += scores[k].fmeasure * 100
    n = max(1, len(refs))
    return {k: round(v / n, 2) for k, v in totals.items()}


def load_xlsum_validation(max_samples: int | None = None) -> tuple[list[str], list[str], list[str]]:
    from datasets import load_dataset

    ds = load_dataset("csebuetnlp/xlsum", "oromo", split="validation")
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    ids = [str(row.get("id", idx)) for idx, row in enumerate(ds)]
    sources = [row["text"].strip() for row in ds]
    refs = [row["summary"].strip() for row in ds]
    return ids, sources, refs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 2x2 diverse decoding evaluation on XL-Sum validation.")
    parser.add_argument("--adapter-dir", type=Path, default=Path("artifacts/models/afriteva_title_free_om"))
    parser.add_argument("--window-tokens", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--diversity-penalty", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full XL-Sum validation split")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/metrics/phase1_diverse"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ids, sources, refs = load_xlsum_validation(max_samples=args.max_samples or None)

    config_snapshot = {
        "adapter_dir": str(args.adapter_dir),
        "split": "csebuetnlp/xlsum[oromo]:validation",
        "n_docs": len(sources),
        "window_tokens": args.window_tokens,
        "batch_size": args.batch_size,
        "diversity_penalty": args.diversity_penalty,
        "mbart_gen_kwargs": MBART_GEN_KWARGS,
        "diverse_beam_custom_generate": DIVERSE_BEAM_CUSTOM_GENERATE,
        "diverse_beam_revision": DIVERSE_BEAM_REVISION,
        "configs": PHASE1_CONFIGS,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")

    tokenizer, model = load_summarizer(args.adapter_dir, device=args.device)
    summary_rows: list[dict] = []
    preds_by_cfg: dict[str, list[str]] = {}

    for cfg_name, cfg in PHASE1_CONFIGS.items():
        t0 = time.time()
        results = summarize_bullets_batch(
            sources,
            tokenizer,
            model,
            max_tokens=args.window_tokens,
            batch_size=args.batch_size,
            diversity_penalty=args.diversity_penalty,
            **cfg,
        )
        elapsed = time.time() - t0
        preds = [" ".join(bullets) for bullets, _ in results]
        preds_by_cfg[cfg_name] = preds

        ent = entity_precision_source(sources, preds)
        priors = person_title_hallucination_rate(sources, preds)
        rouge = compute_rouge(refs, preds)
        row = {
            "config": cfg_name,
            "n_docs": len(sources),
            "window_tokens": args.window_tokens,
            "total_s": round(elapsed, 2),
            "s_per_doc": round(elapsed / max(1, len(sources)), 3),
            **rouge,
            **ent,
            **priors,
        }
        summary_rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    (args.output_dir / "results.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save per-document predictions and flags for qualitative faithfulness inspection
    fieldnames = ["id", "reference", "source"]
    for cfg_name in PHASE1_CONFIGS:
        fieldnames.extend([cfg_name, f"{cfg_name}_unsupported", f"{cfg_name}_priors"])

    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (doc_id, src, ref) in enumerate(zip(ids, sources, refs)):
            out_row = {"id": doc_id, "reference": ref, "source": src}
            for cfg_name in PHASE1_CONFIGS:
                pred = preds_by_cfg[cfg_name][idx]
                _, bad_ents = unsupported_entities(src, pred)
                priors = ungrounded_person_title_priors(src, pred)
                out_row[cfg_name] = pred
                out_row[f"{cfg_name}_unsupported"] = "; ".join(bad_ents)
                out_row[f"{cfg_name}_priors"] = "; ".join(priors)
            writer.writerow(out_row)


if __name__ == "__main__":
    main()
