"""Research Phase 2 — Controlled Evaluation: Standard 4-Beam + Entity Guard vs. Source-Gated Suppression.

Fixed settings (identical to Phase 1):
- Model: AfriTeVa V2 Base (artifacts/models/afriteva_title_free_om)
- Data: artifacts/data/phase1_diverse/xlsum_oromo_validation.jsonl (200 articles)
- Window size: 180 tokens
- Batch size: 8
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

from scripts.eval_summarization_guard import compute_rouge
from src.pipeline import (
    MBART_GEN_KWARGS,
    PRIOR_PHRASE_FAMILIES,
    load_summarizer,
    summarize_bullets_batch,
)
from src.summary_metrics import (
    entity_precision_source,
    person_title_hallucination_rate,
    repeat_3gram_pct,
    ungrounded_person_title_priors,
    unsupported_entities,
)

PHASE2_CONFIGS: dict[str, dict] = {
    "rerank_entity_guard": {
        "faithfulness_rerank": True,
        "entity_guard": True,
        "source_entity_suppression": False,
        "diverse_beams": False,
    },
    "rerank_entity_guard_suppressed": {
        "faithfulness_rerank": True,
        "entity_guard": True,
        "source_entity_suppression": True,
        "diverse_beams": False,
    },
}


def load_static_xlsum_validation(data_path: Path, max_samples: int = 200) -> tuple[list[str], list[str], list[str]]:
    ids: list[str] = []
    sources: list[str] = []
    refs: list[str] = []
    with data_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            src = (row.get("text") or "").strip()
            if not src:
                continue
            ids.append(str(row.get("id") or len(ids)))
            sources.append(src)
            refs.append((row.get("summary") or "").strip())
            if max_samples and len(sources) >= max_samples:
                break
    return ids, sources, refs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 controlled 200-doc evaluation.")
    parser.add_argument("--adapter-dir", type=Path, default=Path("artifacts/models/afriteva_title_free_om"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/data/phase1_diverse/xlsum_oromo_validation.jsonl"))
    parser.add_argument("--window-tokens", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/metrics/phase2_suppression"))
    args = parser.parse_args()

    ids, sources, refs = load_static_xlsum_validation(args.data, max_samples=args.max_samples)
    if not sources:
        raise SystemExit(f"No evaluation rows found in {args.data}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "adapter_dir": str(args.adapter_dir),
        "data_path": str(args.data),
        "n_docs": len(sources),
        "window_tokens": args.window_tokens,
        "batch_size": args.batch_size,
        "mbart_gen_kwargs": MBART_GEN_KWARGS,
        "prior_phrase_families": [
            {"stems": list(stems), "forms": list(forms)} for stems, forms in PRIOR_PHRASE_FAMILIES
        ],
        "configs": PHASE2_CONFIGS,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    tokenizer, model = load_summarizer(args.adapter_dir, device=args.device)
    metric_rows: list[dict] = []
    preds_by_cfg: dict[str, list[str]] = {}

    for cfg_name, cfg in PHASE2_CONFIGS.items():
        t0 = time.time()
        results = summarize_bullets_batch(
            sources,
            tokenizer,
            model,
            max_tokens=args.window_tokens,
            batch_size=args.batch_size,
            **cfg,
        )
        elapsed = time.time() - t0
        preds = [" ".join(bullets) for bullets, _ in results]
        preds_by_cfg[cfg_name] = preds

        ent = entity_precision_source(sources, preds)
        priors = person_title_hallucination_rate(sources, preds)
        rouge = compute_rouge(refs, preds)
        metric_rows.append(
            {
                "config": cfg_name,
                "n_docs": len(sources),
                "window_tokens": args.window_tokens,
                "total_s": round(elapsed, 2),
                "s_per_doc": round(elapsed / max(1, len(sources)), 3),
                "repeat_3gram_pct": repeat_3gram_pct(preds),
                **rouge,
                **ent,
                **priors,
            }
        )

    (args.output_dir / "results.json").write_text(json.dumps(metric_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = ["id", "reference", "source"]
    for cfg_name in PHASE2_CONFIGS:
        fieldnames.extend([cfg_name, f"{cfg_name}_unsupported", f"{cfg_name}_priors"])

    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, doc_id in enumerate(ids):
            row = {"id": doc_id, "reference": refs[idx], "source": sources[idx]}
            for cfg_name in PHASE2_CONFIGS:
                pred = preds_by_cfg[cfg_name][idx]
                _, bad = unsupported_entities(sources[idx], pred)
                pri = ungrounded_person_title_priors(sources[idx], pred)
                row[cfg_name] = pred
                row[f"{cfg_name}_unsupported"] = "; ".join(bad)
                row[f"{cfg_name}_priors"] = "; ".join(pri)
            writer.writerow(row)

    print(json.dumps(metric_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
