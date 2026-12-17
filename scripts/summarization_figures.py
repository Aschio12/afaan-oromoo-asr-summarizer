"""Figures for the Stage 2 summarization evaluation (Figures 3-5 in paper/main.tex).

Reads only saved artifacts:
  artifacts/metrics/mbart/honest_eval_results.json
  artifacts/metrics/mbart/honest_eval_predictions.csv
  artifacts/metrics/mbart/mbart_title_free_eval_results.json
  artifacts/metrics/afriteva/afriteva_title_free_eval_results.json
  artifacts/metrics/mbart/summarization_data_audit.json

Usage: python scripts/summarization_figures.py [OUT_DIR]
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
MBART_METRICS = ROOT / "artifacts/metrics/mbart"
AFRITEVA_METRICS = ROOT / "artifacts/metrics/afriteva"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/figures/summarization"

# Published XL-Sum Oromo test results (article text only as input).
PUBLISHED = [
    ("mT5-base\nHasan 2021", 18.70, 6.17, 16.19),
    ("AfriTeVa V2\nbase, 2023", 18.5, 6.1, 16.0),
    ("AfriTeVa V2\nLarge, 2024", 22.1, 7.9, 19.0),
]

BLUE, TEAL, PURPLE, ORANGE, GREY, GREEN, RED = (
    "#2563eb",
    "#0d9488",
    "#7c3aed",
    "#ea580c",
    "#94a3b8",
    "#16a34a",
    "#dc2626",
)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load():
    res08 = json.loads((MBART_METRICS / "honest_eval_results.json").read_text(encoding="utf-8"))["results"]
    res19 = json.loads((MBART_METRICS / "mbart_title_free_eval_results.json").read_text(encoding="utf-8"))["results"]
    res20 = json.loads((AFRITEVA_METRICS / "afriteva_title_free_eval_results.json").read_text(encoding="utf-8"))["results"]
    base = json.loads((MBART_METRICS / "summarization_data_audit.json").read_text(encoding="utf-8"))["baselines_test"]
    with (MBART_METRICS / "honest_eval_predictions.csv").open(newline="", encoding="utf-8") as f:
        bullets = [len([b for b in row["E_08_asr_bullets"].split(" || ") if b.strip()]) for row in csv.DictReader(f)]
    return res08, res19, res20, base, bullets


def bar_labels(ax, bars, fmt="{:.2f}", pad=0.3):
    for b in bars:
        val = b.get_height()
        # Avoid IEEE-754 half-to-even drift (e.g. 19.95 -> 19.9) so bar labels match table rounding.
        disp = val + 1e-9 if fmt.startswith("{:.1f") else val
        ax.text(
            b.get_x() + b.get_width() / 2,
            val + pad,
            fmt.format(disp),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )


def fig_fair_comparison(res08, res19, res20, base):
    """ROUGE-1/2/L for article-only systems (including title-free mBART-50 and AfriTeVa V2 Base) vs. title-fed."""
    rows = [
        ("mBART-50\n(Title-trained)\narticle", res08["B_08_text_512"], BLUE),
        ("mBART-50\n(Title-trained)\nbullets", res08["E_08_asr_bullets"], BLUE),
        ("mBART-50\n(Title-free)\narticle", res19["B_tf_text_512"], TEAL),
        ("AfriTeVa V2 Base\n(Title-free)\narticle", res20["B_af_text_512"], PURPLE),
        ("AfriTeVa V2 Base\n(Title-free)\nbullets", res20["E_af_asr_bullets"], PURPLE),
        ("Lead-1\n(first sent.)", base["lead1_first_sentence"], GREY),
        ("Lead-2\n(first 2 sents.)", base["lead2_first_two_sentences"], GREY),
    ]
    rows += [(n, {"rouge1": r1, "rouge2": r2, "rougeL": rl}, GREEN) for n, r1, r2, rl in PUBLISHED]
    rows += [
        ("mBART-50\n(Title-trained)\ntitle+article", res08["A_08_title_text_512"], "#93c5fd"),
        ("Title copied\nas summary", base["title_as_summary"], ORANGE),
    ]

    fig, ax = plt.subplots(figsize=(14.5, 4.9))
    w = 0.27
    for i, (_, r, color) in enumerate(rows):
        bars = ax.bar(
            [i - w, i, i + w],
            [r["rouge1"], r["rouge2"], r["rougeL"]],
            w,
            color=color,
            alpha=1.0,
            edgecolor="white",
        )
        bars[1].set_alpha(0.75)
        bars[2].set_alpha(0.5)
        bar_labels(ax, bars[:1])
    ax.axvspan(9.5, 11.5, color="#f1f5f9", zorder=0)
    ax.text(10.5, 29.6, "Title + article\n(unavailable in broadcasts)", ha="center", fontsize=8.5, color="#475569")
    ax.axvspan(-0.5, 9.5, color="#ffffff", zorder=0)
    ax.text(4.5, 30.6, "Article text only (broadcast setting)", ha="center", fontsize=8.5, color="#475569")
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7.8)
    ax.set_ylim(0, 32.5)
    ax.set_ylabel("Score (F1 x 100, higher is better)")
    ax.set_title(
        "XL-Sum Oromo test (n=757): Oromo-pretrained AfriTeVa V2 Base (Title-free) breaks the Lead-1/Lead-2 ceiling",
        fontweight="bold",
        fontsize=10.8,
    )
    ax.legend(
        handles=[Patch(color="#334155", alpha=a, label=l) for a, l in ((1, "ROUGE-1"), (0.75, "ROUGE-2"), (0.5, "ROUGE-L"))]
        + [
            Patch(color=BLUE, label="mBART-50 (Title-trained)"),
            Patch(color=TEAL, label="mBART-50 (Title-free)"),
            Patch(color=PURPLE, label="AfriTeVa V2 Base (Title-free)"),
            Patch(color=GREY, label="Lead baseline"),
            Patch(color=GREEN, label="Published (article only)"),
            Patch(color=ORANGE, label="Title-copy baseline"),
        ],
        loc="upper left",
        fontsize=7.8,
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.0, 0.93),
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig6_fair_comparison.png", dpi=160)
    plt.close(fig)


def fig_title_dependence(res08, res19, res20):
    """Compare Title-trained vs. Title-free mBART-50 and AfriTeVa V2 Base on ROUGE-1, opening copy, and length."""
    names = [
        (res08["A_08_title_text_512"], "mBART (TT)\ntitle+art.", "#93c5fd"),
        (res08["B_08_text_512"], "mBART (TT)\narticle", BLUE),
        (res08["E_08_asr_bullets"], "mBART (TT)\nbullets", BLUE),
        (res19["B_tf_text_512"], "mBART (TF)\narticle", TEAL),
        (res19["E_tf_asr_bullets"], "mBART (TF)\nbullets", TEAL),
        (res20["B_af_text_512"], "AfriTeVa (TF)\narticle", PURPLE),
        (res20["E_af_asr_bullets"], "AfriTeVa (TF)\nbullets", PURPLE),
    ]
    colors = [c for _, _, c in names]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))
    panels = [
        ("rouge1", "ROUGE-1", "Title-free AfriTeVa recovers ROUGE-1"),
        ("lead_copy_pct", "% of summaries copying opening*", "Title-free training cuts opening copying"),
        ("pred_words_mean", "Words per summary", "Chunked bullets produce longer outputs"),
    ]
    for ax, (key, ylabel, title) in zip(axes, panels):
        vals = [r[key] for r, _, _ in names]
        bars = ax.bar(range(len(names)), vals, color=colors, edgecolor="white")
        bar_labels(ax, bars, "{:.1f}", pad=max(vals) * 0.012)
        ax.set_xticks(range(len(names)), [lbl for _, lbl, _ in names], fontsize=7.6, rotation=32, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.2)
    axes[1].text(6.4, axes[1].get_ylim()[1] * 0.95, "human references: 0%", color=RED, fontsize=8.5, ha="right", va="top")
    axes[2].axhline(res08["reference_summaries"]["pred_words_mean"], color=RED, ls="--", lw=1)
    axes[2].text(
        3.2,
        res08["reference_summaries"]["pred_words_mean"] + 1.0,
        "human references: 19.3",
        color=RED,
        fontsize=8,
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85),
    )
    fig.text(
        0.5,
        0.005,
        "*More than 80% of words come from the first 300 characters of the source (or any chunk for bullets). "
        "TT = Title-trained, TF = Title-free; n=757 XL-Sum Oromo test articles.",
        ha="center",
        fontsize=8,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig7_title_dependence.png", dpi=160)
    plt.close(fig)


def fig_bullets_and_faithfulness(res08, res19, res20, bullets):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1, 1.55]})
    counts = Counter(bullets)
    xs = sorted(counts)
    bars = axes[0].bar(xs, [counts[x] for x in xs], color=BLUE, edgecolor="white")
    bar_labels(axes[0], bars, "{:.0f}", pad=4)
    axes[0].set_xlabel("Bullets per article")
    axes[0].set_ylabel("Articles")
    axes[0].set_title(
        f"Chunk-then-summarize: {sum(bullets) / len(bullets):.2f} bullets/article",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].set_xticks(xs)

    entries = [
        (res08["reference_summaries"], "Human\nrefs.", RED),
        (res08["A_08_title_text_512"], "mBART (TT)\ntitle+art.", "#93c5fd"),
        (res08["B_08_text_512"], "mBART (TT)\narticle", BLUE),
        (res08["E_08_asr_bullets"], "mBART (TT)\nbullets", BLUE),
        (res19["B_tf_text_512"], "mBART (TF)\narticle", TEAL),
        (res19["E_tf_asr_bullets"], "mBART (TF)\nbullets", TEAL),
        (res20["B_af_text_512"], "AfriTeVa (TF)\narticle", PURPLE),
        (res20["E_af_asr_bullets"], "AfriTeVa (TF)\nbullets", PURPLE),
    ]
    vals = [r["pct_summaries_with_unsupported_entity"] for r, _, _ in entries]
    bars = axes[1].bar(range(len(entries)), vals, color=[c for *_, c in entries], edgecolor="white")
    bar_labels(axes[1], bars, "{:.1f}%", pad=0.4)
    axes[1].set_xticks(range(len(entries)), [lbl for _, lbl, _ in entries], fontsize=7.5)
    axes[1].set_ylabel("% of outputs with >=1 unsupported entity")
    axes[1].set_title("Breaking the copy shortcut exposes entity hallucinations", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, max(vals) * 1.2)
    fig.text(
        0.5,
        0.005,
        "Entity = run of capitalized words; supported if any word shares a 5-letter prefix with a source word. "
        "TT = Title-trained, TF = Title-free; n=757 XL-Sum Oromo test.",
        ha="center",
        fontsize=8,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig8_bullets_and_faithfulness.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res08, res19, res20, base, bullets = load()
    fig_fair_comparison(res08, res19, res20, base)
    fig_title_dependence(res08, res19, res20)
    fig_bullets_and_faithfulness(res08, res19, res20, bullets)
    print("wrote", *sorted(p.name for p in OUT.glob("fig[678]_*.png")))
