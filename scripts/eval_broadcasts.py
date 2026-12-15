#!/usr/bin/env python3
"""Oracle vs. Cascade evaluation on real BBC/VOA Afaan Oromoo broadcast clips.

Expected input: ``data/broadcasts/manifest.csv`` with columns:
    audio_file, source, reference_transcript, reference_summary

Outputs:
    artifacts/metrics/cascade/broadcast_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import evaluate
from jiwer import cer, wer

from src.normalize import normalize_qubee_asr, normalize_qubee_text
from src.pipeline import OromoBroadcastPipeline, summarize_bullets
from src.summary_metrics import bullet_lead_copy_pct, bullet_repeat_3gram_pct, entity_precision_source

DEFAULT_MANIFEST = Path("data/broadcasts/manifest.csv")
DEFAULT_OUT = Path("artifacts/metrics/cascade/broadcast_eval.json")
DEFAULT_WHISPER = Path("artifacts/models/whisper_lora_om_continued")
DEFAULT_MBART = Path("artifacts/models/mbart_title_free_om")


def _score_summaries(preds: list[str], refs: list[str], sources: list[str], rouge, chrf) -> dict:
    r = rouge.compute(predictions=preds, references=refs)
    out = {k: round(r[k] * 100, 2) for k in ("rouge1", "rouge2", "rougeL")}
    out["chrf++"] = round(chrf.compute(predictions=preds, references=refs, word_order=2)["score"], 2)
    out.update(entity_precision_source(sources, preds))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Oracle vs. Cascade on real broadcast clips.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--whisper-adapter", type=Path, default=DEFAULT_WHISPER)
    parser.add_argument("--mbart-adapter", type=Path, default=DEFAULT_MBART)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(
            f"Manifest not found at {args.manifest}. See data/broadcasts/README.md for the expected format."
        )

    with args.manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{args.manifest} has 0 rows.")

    pipe = OromoBroadcastPipeline(args.whisper_adapter, args.mbart_adapter)
    rouge = evaluate.load("rouge")
    chrf = evaluate.load("chrf")

    ref_transcripts_asr: list[str] = []
    hyp_transcripts_asr: list[str] = []
    ref_summaries: list[str] = []
    oracle_joined: list[str] = []
    cascade_joined: list[str] = []
    oracle_bullets_all: list[list[str]] = []
    cascade_bullets_all: list[list[str]] = []
    oracle_windows_all: list[list[str]] = []
    cascade_windows_all: list[list[str]] = []
    clip_records: list[dict] = []

    for row in rows:
        audio_path = args.manifest.parent / row["audio_file"]
        res = pipe.run(audio_path)

        ref_tr_disp = normalize_qubee_text(row["reference_transcript"])
        ref_tr_asr = normalize_qubee_asr(row["reference_transcript"])
        ref_sum = normalize_qubee_text(row["reference_summary"])

        o_bullets, o_windows = summarize_bullets(ref_tr_disp, pipe.m_tokenizer, pipe.m_model)

        ref_transcripts_asr.append(ref_tr_asr)
        hyp_transcripts_asr.append(res.transcript)
        ref_summaries.append(ref_sum)
        oracle_joined.append(" ".join(o_bullets))
        cascade_joined.append(" ".join(res.bullets))
        oracle_bullets_all.append(o_bullets)
        cascade_bullets_all.append(res.bullets)
        oracle_windows_all.append(o_windows)
        cascade_windows_all.append(res.windows)

        clip_records.append(
            {
                "audio_file": row["audio_file"],
                "source": row.get("source", ""),
                "audio_seconds": res.audio_seconds,
                "timings": res.timings,
                "wer_pct": round(wer(ref_tr_asr, res.transcript) * 100, 2),
                "cer_pct": round(cer(ref_tr_asr, res.transcript) * 100, 2),
                "oracle_bullets": o_bullets,
                "cascade_bullets": res.bullets,
                "transcript": res.transcript,
            }
        )

    oracle_metrics = _score_summaries(oracle_joined, ref_summaries, [normalize_qubee_text(r["reference_transcript"]) for r in rows], rouge, chrf)
    oracle_metrics["lead_copy_pct"] = bullet_lead_copy_pct(oracle_windows_all, oracle_bullets_all)
    oracle_metrics["repeat_3gram_pct"] = bullet_repeat_3gram_pct(oracle_bullets_all)

    cascade_metrics = _score_summaries(cascade_joined, ref_summaries, [normalize_qubee_text(r["reference_transcript"]) for r in rows], rouge, chrf)
    cascade_metrics["lead_copy_pct"] = bullet_lead_copy_pct(cascade_windows_all, cascade_bullets_all)
    cascade_metrics["repeat_3gram_pct"] = bullet_repeat_3gram_pct(cascade_bullets_all)

    payload = {
        "n_clips": len(rows),
        "asr_overall": {
            "wer_pct": round(wer(ref_transcripts_asr, hyp_transcripts_asr) * 100, 2),
            "cer_pct": round(cer(ref_transcripts_asr, hyp_transcripts_asr) * 100, 2),
        },
        "oracle_summary": oracle_metrics,
        "cascade_summary": cascade_metrics,
        "clips": clip_records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(json.dumps({k: payload[k] for k in ("n_clips", "asr_overall", "oracle_summary", "cascade_summary")}, indent=2))


if __name__ == "__main__":
    main()
