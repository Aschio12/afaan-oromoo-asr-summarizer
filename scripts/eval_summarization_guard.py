"""A/B evaluation script for summarization faithfulness & window-size sweeps.

Compares baseline decoding against experimental opt-in configurations:
- ``baseline``: standard 4-beam decoding
- ``rerank_only``: faithfulness beam reranking
- ``rerank_entity_guard``: reranking + person/title prior penalty
- ``diverse_entity_guard``: diverse beam search + person/title prior penalty

Across window sizes (default: 120, 180, 200, 400 tokens), reports:
- ``entity_precision_source_pct`` and ``pct_summaries_with_unsupported_entity``
- ``person_title_prior_hits`` and ``pct_summaries_with_person_title_prior``
- ``pct_summaries_with_ungrounded_cap_token``
- ROUGE-1 / ROUGE-2 / ROUGE-L (when references are provided and ``rouge_score`` is available)
- Mean latency per document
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

from src.pipeline import load_summarizer, summarize_bullets_batch
from src.summary_metrics import entity_precision_source, person_title_hallucination_rate, repeat_3gram_pct

CONFIGS: dict[str, dict] = {
    "baseline": {"faithfulness_rerank": False, "entity_guard": False, "source_entity_suppression": False, "diverse_beams": False},
    "rerank_only": {"faithfulness_rerank": True, "entity_guard": False, "source_entity_suppression": False, "diverse_beams": False},
    "rerank_entity_guard": {"faithfulness_rerank": True, "entity_guard": True, "source_entity_suppression": False, "diverse_beams": False},
    "rerank_entity_guard_suppressed": {"faithfulness_rerank": True, "entity_guard": True, "source_entity_suppression": True, "diverse_beams": False},
    "diverse_entity_guard": {"faithfulness_rerank": True, "entity_guard": True, "source_entity_suppression": False, "diverse_beams": True},
}


def load_eval_rows(
    data_path: Path,
    source_col: str = "text",
    ref_col: str = "summary",
    max_samples: int | None = None,
) -> tuple[list[str], list[str]]:
    """Load source texts and optional reference summaries from JSONL or CSV."""
    sources: list[str] = []
    refs: list[str] = []
    if data_path.suffix.lower() == ".jsonl":
        with data_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                src = (row.get(source_col) or "").strip()
                if not src:
                    continue
                sources.append(src)
                refs.append((row.get(ref_col) or "").strip())
                if max_samples and len(sources) >= max_samples:
                    break
    elif data_path.suffix.lower() == ".csv":
        with data_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                src = (row.get(source_col) or "").strip()
                if not src:
                    continue
                sources.append(src)
                refs.append((row.get(ref_col) or "").strip())
                if max_samples and len(sources) >= max_samples:
                    break
    else:
        raise ValueError(f"Unsupported input format: {data_path.suffix} (expected .jsonl or .csv)")
    return sources, refs


def compute_rouge(refs: list[str], preds: list[str]) -> dict[str, float | None]:
    """Compute mean ROUGE-1/2/L F1 if references are non-empty and rouge_score is installed."""
    if not any(refs):
        return {"rouge1": None, "rouge2": None, "rougeL": None}
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return {"rouge1": None, "rouge2": None, "rougeL": None}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    count = 0
    for ref, pred in zip(refs, preds):
        if not ref:
            continue
        scores = scorer.score(ref, pred)
        for k in totals:
            totals[k] += scores[k].fmeasure * 100
        count += 1
    if not count:
        return {"rouge1": None, "rouge2": None, "rougeL": None}
    return {k: round(v / count, 2) for k, v in totals.items()}


def evaluate_matrix(
    adapter_dir: Path,
    sources: list[str],
    refs: list[str],
    window_sizes: list[int],
    configs: list[str],
    batch_size: int = 8,
    diversity_penalty: float = 0.5,
    device: str = "cuda",
) -> list[dict]:
    """Run A/B evaluation over ``configs`` x ``window_sizes`` and return metric rows."""
    tokenizer, model = load_summarizer(adapter_dir, device=device)
    rows: list[dict] = []
    for win in window_sizes:
        for cfg_name in configs:
            cfg = CONFIGS[cfg_name]
            t0 = time.time()
            results = summarize_bullets_batch(
                sources,
                tokenizer,
                model,
                max_tokens=win,
                batch_size=batch_size,
                diversity_penalty=diversity_penalty,
                **cfg,
            )
            elapsed = time.time() - t0
            preds = [" ".join(bullets) for bullets, _ in results]
            ent = entity_precision_source(sources, preds)
            priors = person_title_hallucination_rate(sources, preds)
            rouge = compute_rouge(refs, preds)
            rows.append(
                {
                    "window_tokens": win,
                    "config": cfg_name,
                    "n_docs": len(sources),
                    "s_per_doc": round(elapsed / max(1, len(sources)), 3),
                    "repeat_3gram_pct": repeat_3gram_pct(preds),
                    **ent,
                    **priors,
                    **rouge,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate A/B summarization faithfulness guards and window sizes.")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Path to fine-tuned summarizer adapter.")
    parser.add_argument("--data", type=Path, required=True, help="Path to .jsonl or .csv evaluation file.")
    parser.add_argument("--source-col", default="text", help="Source column/field name.")
    parser.add_argument("--ref-col", default="summary", help="Reference summary column/field name.")
    parser.add_argument("--max-samples", type=int, default=100, help="Max samples to evaluate (0 = all).")
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[120, 180, 200, 400])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()), choices=list(CONFIGS.keys()))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--diversity-penalty", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    sources, refs = load_eval_rows(
        args.data,
        source_col=args.source_col,
        ref_col=args.ref_col,
        max_samples=args.max_samples or None,
    )
    if not sources:
        raise SystemExit(f"No evaluation rows found in {args.data} using column '{args.source_col}'.")

    rows = evaluate_matrix(
        args.adapter_dir,
        sources,
        refs,
        window_sizes=args.window_sizes,
        configs=args.configs,
        batch_size=args.batch_size,
        diversity_penalty=args.diversity_penalty,
        device=args.device,
    )
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
