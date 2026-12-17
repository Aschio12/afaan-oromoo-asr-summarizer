"""Regenerate Figure 2 (continued Whisper-LoRA training curves) without internal IDs or label overlap.

Reads:
  artifacts/metrics/whisper/continued_training_log_history.json

Writes:
  docs/figures/asr_research/fig5_continued_training_curves.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "artifacts/metrics/whisper/continued_training_log_history.json"
OUT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/figures/asr_research/fig5_continued_training_curves.png"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def main() -> None:
    history = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    train_pts = [x for x in history if "loss" in x]
    eval_pts = [x for x in history if "eval_wer" in x]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Left: Train & Eval Loss
    axes[0].plot([x["step"] for x in train_pts], [x["loss"] for x in train_pts], color="#2563eb", lw=2, label="Train loss")
    axes[0].plot([x["step"] for x in eval_pts], [x["eval_loss"] for x in eval_pts], "o-", color="#dc2626", lw=2, label="Eval loss")
    axes[0].set_title("Loss (continued +1,000 steps)", fontweight="bold", fontsize=10.5)
    axes[0].set_xlabel("Continued training step")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.25)

    # Middle: Greedy WER on 300-clip dev subset (overall, seen, unseen)
    steps = [x["step"] for x in eval_pts]
    overall = [x["eval_wer"] for x in eval_pts]
    seen = [x["eval_wer_seen_exact"] for x in eval_pts]
    unseen = [x["eval_wer_unseen"] for x in eval_pts]

    axes[1].plot(steps, unseen, "s--", color="#ea580c", lw=2, label="Unseen sentences (n=150)")
    axes[1].plot(steps, overall, "o-", color="#0f172a", lw=2.2, label="Overall (n=300)")
    axes[1].plot(steps, seen, "^:", color="#0d9488", lw=2, label="Seen sentences (n=150)")

    # Place step-0 and step-1000 labels with explicit vertical offsets so none collide
    offsets = {
        "unseen": (0, 8, "bottom"),
        "overall": (10, 6, "bottom"),
        "seen": (0, -11, "top"),
    }
    for key, vals, color in (("unseen", unseen, "#ea580c"), ("overall", overall, "#0f172a"), ("seen", seen, "#0d9488")):
        dx, dy, va = offsets[key]
        for idx in (0, -1):
            ha = "left" if idx == 0 and dx > 0 else ("right" if idx == -1 and dx > 0 else "center")
            x_off = -dx if idx == -1 and dx > 0 else dx
            y_off = -10 if (key == "overall" and idx == -1) else dy
            va_eff = "top" if (key == "overall" and idx == -1) else va
            axes[1].annotate(
                f"{vals[idx]:.2f}",
                xy=(steps[idx], vals[idx]),
                xytext=(x_off, y_off),
                textcoords="offset points",
                ha=ha,
                va=va_eff,
                fontsize=8.5,
                fontweight="bold",
                color=color,
            )

    axes[1].set_title("Greedy WER on 300-clip dev subset", fontweight="bold", fontsize=10.5)
    axes[1].set_xlabel("Continued training step")
    axes[1].set_ylabel("WER (%, lower is better)")
    axes[1].set_xlim(-80, 1120)
    axes[1].set_ylim(24.5, 39.0)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[1].grid(alpha=0.25)

    # Right: Learning rate schedule
    axes[2].plot([x["step"] for x in train_pts], [x["learning_rate"] * 1e4 for x in train_pts], color="#7c3aed", lw=2)
    axes[2].set_title("Restarted LR schedule (peak 3.51e-4)", fontweight="bold", fontsize=10.5)
    axes[2].set_xlabel("Continued training step")
    axes[2].set_ylabel("Learning rate (x 1e-4)")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Whisper-LoRA (2k -> 3k): Continued Training Curves on Sagalee", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160)
    plt.close(fig)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
