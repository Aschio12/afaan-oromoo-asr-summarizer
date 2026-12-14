#!/usr/bin/env python3
"""Generate notebooks/19_mbart_title_free/ for title-free mBART-50 LoRA training and honest test eval."""

import json
from pathlib import Path

REPO_SHA = "ba5e95f"
KERNEL_ID = "bemnetmussa/afaan-oromoo-mbart-title-free"
NB_DIR = Path("notebooks/19_mbart_title_free")
NB_PATH = NB_DIR / "19_mbart_title_free.ipynb"
META_PATH = NB_DIR / "kernel-metadata.json"


def md_cell(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str) -> dict:
    lines = code.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


cells = [
    md_cell(
        """# Notebook 19: Title-Free mBART-50 LoRA Training & Honest Test Evaluation

**Goal:** Fix the headline shortcut identified in Notebook 16 (`paper/main.pdf` Section 6.3 / Decision 15) where `title + article` training caused `mBART-50` LoRA (`08`) to rely on the headline (`19.46` ROUGE-1 with title vs. `11.32` article-only, with `55.5%` opening-sentence copying).

**Protocol:**
1. Train `facebook/mbart-large-50-many-to-many-mmt` with LoRA (`r=16`, `alpha=32`, attention projections) strictly on **title-free** `XL-Sum` Oromo (`text -> summary`), using a deterministic **50% clean Qubee + 50% ASR-style** (lowercased, unpunctuated) input mix without synthetic character typos.
2. Evaluate the best checkpoint (`metric_for_best_model="rougeL"`) directly on the full held-out `XL-Sum` Oromo test set (`n=757`) using the exact `src/` pipeline and metrics from Notebook 16."""
    ),
    code_cell(
        """!pip uninstall -y -q torchao && pip install -q "datasets>=2.19.0,<4.0.0" transformers accelerate peft evaluate rouge-score sacrebleu sentencepiece jiwer torchaudio soundfile tensorboard"""
    ),
    code_cell(
        f"""import os
import urllib.request

REPO_SHA = "{REPO_SHA}"
os.makedirs("src", exist_ok=True)
for fname in ["__init__.py", "audio.py", "normalize.py", "pipeline.py", "summary_metrics.py"]:
    url = f"https://raw.githubusercontent.com/BemnetMussa/afaan-oromoo-asr-summarizer/{{REPO_SHA}}/src/{{fname}}"
    urllib.request.urlretrieve(url, f"src/{{fname}}")
print("Synced src/ at commit:", REPO_SHA, sorted(os.listdir("src")))"""
    ),
    code_cell(
        """import json
import os
import random
import time
from collections import Counter

import evaluate
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    DataCollatorForSeq2Seq,
    MBart50TokenizerFast,
    MBartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)

from src.normalize import normalize_qubee_asr, normalize_qubee_text
from src.pipeline import (
    MBART_BASE,
    MBART_GEN_KWARGS,
    MBART_LANGUAGE,
    MBART_MAX_INPUT_TOKENS,
    WINDOW_TOKENS,
    summarize_bullets_batch,
    summarize_texts,
)
from src.summary_metrics import (
    audit_sample,
    bullet_lead_copy_pct,
    bullet_repeat_3gram_pct,
    entity_precision_source,
    lead_copy_pct,
    repeat_3gram_pct,
)

SEED = 42
SMOKE_TEST = False
OUT_ROOT = "/kaggle/working"
ADAPTER_OUT_DIR = f"{OUT_ROOT}/mbart_title_free_om"
os.makedirs(ADAPTER_OUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
set_seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device, "| GPU count:", torch.cuda.device_count() if device == "cuda" else 0)
if device == "cuda":
    print("GPU 0:", torch.cuda.get_device_name(0))"""
    ),
    md_cell("## 1. Load XL-Sum Oromo & Verify Zero Split Leakage"),
    code_cell(
        """xlsum = load_dataset("csebuetnlp/xlsum", "oromo", trust_remote_code=True)

def norm_key(x: str) -> str:
    return " ".join((x or "").lower().split())

val_texts = set(norm_key(t) for t in xlsum["validation"]["text"])
test_texts = set(norm_key(t) for t in xlsum["test"]["text"])
val_ids = set(xlsum["validation"]["id"])
test_ids = set(xlsum["test"]["id"])

clean_train_raw = xlsum["train"].filter(
    lambda r: norm_key(r["text"]) not in val_texts
    and norm_key(r["text"]) not in test_texts
    and r["id"] not in val_ids
    and r["id"] not in test_ids
)

train_ids = set(clean_train_raw["id"])
train_texts = set(norm_key(t) for t in clean_train_raw["text"])

split_report = {
    "raw_counts": {s: len(xlsum[s]) for s in ["train", "validation", "test"]},
    "filtered_train_count": len(clean_train_raw),
    "removed_from_train": len(xlsum["train"]) - len(clean_train_raw),
    "overlap_train_val_texts": len(train_texts & val_texts),
    "overlap_train_test_texts": len(train_texts & test_texts),
    "overlap_val_test_texts": len(val_texts & test_texts),
}
print("Split & Leakage Report:", json.dumps(split_report, indent=2))
assert split_report["overlap_train_val_texts"] == 0
assert split_report["overlap_train_test_texts"] == 0
assert split_report["overlap_val_test_texts"] == 0"""
    ),
    md_cell("## 2. Initialize mBART-50 + LoRA & Build Title-Free 50/50 Clean + ASR Dataset"),
    code_cell(
        """tokenizer = MBart50TokenizerFast.from_pretrained(MBART_BASE, src_lang=MBART_LANGUAGE, tgt_lang=MBART_LANGUAGE)
model = MBartForConditionalGeneration.from_pretrained(MBART_BASE)
model.generation_config.forced_bos_token_id = tokenizer.lang_code_to_id[MBART_LANGUAGE]

lora_config = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

def build_title_free_split(ds, rng: random.Random, shuffle: bool = True):
    indices = list(range(len(ds)))
    if shuffle:
        rng.shuffle(indices)
    inputs, targets = [], []
    counts = Counter()
    for k, idx in enumerate(indices):
        row = ds[idx]
        body = row["text"]  # Title intentionally excluded
        if k % 2 == 0:
            inputs.append(normalize_qubee_text(body))
            counts["clean_qubee"] += 1
        else:
            inputs.append(normalize_qubee_asr(body))
            counts["asr_style"] += 1
        targets.append(normalize_qubee_text(row["summary"]))
    return inputs, targets, dict(counts)

train_ds_raw = clean_train_raw.select(range(64)) if SMOKE_TEST else clean_train_raw
val_ds_raw = xlsum["validation"].select(range(32)) if SMOKE_TEST else xlsum["validation"]

train_inputs, train_targets, train_counts = build_title_free_split(train_ds_raw, random.Random(SEED), shuffle=True)
val_inputs, val_targets, val_counts = build_title_free_split(val_ds_raw, random.Random(SEED + 1), shuffle=False)

print("Train style counts:", train_counts)
print("Val style counts:", val_counts)
print("Sample train input (first 160 chars):", repr(train_inputs[0][:160]))
print("Sample train target:", repr(train_targets[0]))

def tokenize_pairs(inputs, targets):
    enc = tokenizer(inputs, max_length=MBART_MAX_INPUT_TOKENS, truncation=True)
    lab = tokenizer(text_target=targets, max_length=128, truncation=True)
    enc["labels"] = lab["input_ids"]
    return enc

train_ds = Dataset.from_dict(tokenize_pairs(train_inputs, train_targets))
val_ds = Dataset.from_dict(tokenize_pairs(val_inputs, val_targets))
print(f"Tokenized train_ds={len(train_ds)}, val_ds={len(val_ds)}")"""
    ),
    md_cell("## 3. Fine-Tune Title-Free mBART-50 LoRA"),
    code_cell(
        """rouge = evaluate.load("rouge")

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_preds = [normalize_qubee_text(s) for s in tokenizer.batch_decode(preds, skip_special_tokens=True)]
    decoded_labels = [normalize_qubee_text(s) for s in tokenizer.batch_decode(labels, skip_special_tokens=True)]
    res = rouge.compute(predictions=decoded_preds, references=decoded_labels)
    return {
        "rouge1": round(res["rouge1"] * 100, 2),
        "rouge2": round(res["rouge2"] * 100, 2),
        "rougeL": round(res["rougeL"] * 100, 2),
    }

class LivePrintCallback(TrainerCallback):
    def __init__(self):
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            dt = int(time.time() - self.t0)
            print(f"[{dt:4d}s] step={state.global_step} | {logs}", flush=True)

training_args = Seq2SeqTrainingArguments(
    output_dir=ADAPTER_OUT_DIR,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=5e-4,
    warmup_steps=50,
    num_train_epochs=1 if SMOKE_TEST else 4,
    fp16=(device == "cuda"),
    seed=SEED,
    data_seed=SEED,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=50,
    disable_tqdm=True,
    report_to=["tensorboard"],
    predict_with_generate=True,
    generation_max_length=96,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    greater_is_better=True,
)

t_train_start = time.time()
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    compute_metrics=compute_metrics,
    callbacks=[LivePrintCallback()],
)

trainer.train()
train_wall_s = round(time.time() - t_train_start, 1)
print(f"Training completed in {train_wall_s}s | best_metric_rougeL={trainer.state.best_metric}")

peft_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
BEST_DIR = f"{ADAPTER_OUT_DIR}/best_adapter"
peft_model.save_pretrained(BEST_DIR)
tokenizer.save_pretrained(BEST_DIR)
print("Saved title-free mBART LoRA adapter to:", BEST_DIR)"""
    ),
    md_cell("## 4. Honest Held-Out Test Evaluation (n=757, Matched to Notebook 16)"),
    code_cell(
        """peft_model.eval()
test_raw = xlsum["test"].select(range(24)) if SMOKE_TEST else xlsum["test"]
ids = list(test_raw["id"])
refs = [normalize_qubee_text(s) for s in test_raw["summary"]]
src_title_text = [normalize_qubee_text(f"{t}. {x}") for t, x in zip(test_raw["title"], test_raw["text"])]
src_text = [normalize_qubee_text(x) for x in test_raw["text"]]
src_text_asr = [normalize_qubee_asr(x) for x in test_raw["text"]]
print("Test articles:", len(refs))

chrf = evaluate.load("chrf")

def score(preds, faith_sources):
    r = rouge.compute(predictions=preds, references=refs)
    out = {k: round(r[k] * 100, 2) for k in ("rouge1", "rouge2", "rougeL")}
    out["chrf++"] = round(chrf.compute(predictions=preds, references=refs, word_order=2)["score"], 2)
    out["pred_words_mean"] = round(float(np.mean([len(p.split()) for p in preds])), 1)
    out["repeat_3gram_pct"] = repeat_3gram_pct(preds)
    out["lead_copy_pct"] = lead_copy_pct(src_text, preds)
    out.update(entity_precision_source(faith_sources, preds))
    return out

results = {}
preds_table = {"id": ids, "reference": refs}
timings = {"train_wall_s": train_wall_s}

def run_eval(name, texts, max_input_tokens=MBART_MAX_INPUT_TOKENS, faith_sources=None):
    t0 = time.time()
    preds = summarize_texts(texts, tokenizer, peft_model, batch_size=16, max_input_tokens=max_input_tokens)
    timings[name] = round(time.time() - t0, 1)
    results[name] = score(preds, faith_sources or src_text)
    preds_table[name] = preds
    print(f"{name} ({timings[name]}s):", json.dumps(results[name]), flush=True)

run_eval("B_tf_text_512", src_text)
run_eval("C_tf_text_1024", src_text, max_input_tokens=1024)
run_eval("D_tf_asr_text_512", src_text_asr)

# Chunk-then-summarize bullets on ASR-style text (production broadcast setting)
t0 = time.time()
batch_out = summarize_bullets_batch(src_text_asr, tokenizer, peft_model, batch_size=16)
bullets_all = [b for b, _ in batch_out]
windows_all = [w for _, w in batch_out]
n_windows = [len(w) for _, w in batch_out]
timings["E_tf_asr_bullets"] = round(time.time() - t0, 1)

joined = [" ".join(b) for b in bullets_all]
res_bullets = score(joined, src_text)
res_bullets["lead_copy_pct"] = bullet_lead_copy_pct(windows_all, bullets_all)
res_bullets["repeat_3gram_pct"] = bullet_repeat_3gram_pct(bullets_all)
best_bullet = [
    max(rouge.compute(predictions=[x], references=[ref])["rouge1"] for x in b) * 100 if b else 0.0
    for b, ref in zip(bullets_all, refs)
]
res_bullets.update({
    "windows_mean": round(float(np.mean(n_windows)), 2),
    "bullets_mean": round(float(np.mean([len(b) for b in bullets_all])), 2),
    "pct_single_bullet": round(100 * float(np.mean([len(b) == 1 for b in bullets_all])), 1),
    "best_bullet_rouge1_mean": round(float(np.mean(best_bullet)), 2),
})
results["E_tf_asr_bullets"] = res_bullets
preds_table["E_tf_asr_bullets"] = [" || ".join(b) for b in bullets_all]
preds_table["E_windows"] = [" || ".join(w) for w in windows_all]
print(f"E_tf_asr_bullets ({timings['E_tf_asr_bullets']}s):", json.dumps(res_bullets), flush=True)

# Diagnostic check with title included
run_eval("A_tf_title_text_512", src_title_text, faith_sources=src_title_text)"""
    ),
    md_cell("## 5. Side-by-Side Delta vs. Notebook 08 Baseline & Save Artifacts"),
    code_cell(
        """baseline_08 = {
    "B_08_text_512": {"rouge1": 11.32, "rouge2": 2.97, "rougeL": 9.74, "lead_copy_pct": 55.5},
    "D_08_asr_text_512": {"rouge1": 10.87, "rouge2": 2.67, "rougeL": 9.37, "lead_copy_pct": 45.6},
    "E_08_asr_bullets": {"rouge1": 10.80, "rouge2": 2.44, "rougeL": 8.60, "chrf++": 25.77, "lead_copy_pct": 47.8},
}

comparison_rows = [
    ("Article-only (512 tok)", baseline_08["B_08_text_512"], results["B_tf_text_512"]),
    ("Article-only ASR-style (512 tok)", baseline_08["D_08_asr_text_512"], results["D_tf_asr_text_512"]),
    ("ASR-style Bullets", baseline_08["E_08_asr_bullets"], results["E_tf_asr_bullets"]),
]

print("\\n=== Title-Trained (08) vs. Title-Free (19) on XL-Sum Test ===")
for label, old, new in comparison_rows:
    print(
        f"{label:34s} | R1: {old['rouge1']:5.2f} -> {new['rouge1']:5.2f} ({new['rouge1']-old['rouge1']:+5.2f}) | "
        f"R2: {old['rouge2']:4.2f} -> {new['rouge2']:4.2f} | "
        f"RL: {old['rougeL']:5.2f} -> {new['rougeL']:5.2f} | "
        f"LeadCopy: {old['lead_copy_pct']:4.1f}% -> {new['lead_copy_pct']:4.1f}%"
    )

summary_df = pd.DataFrame(results).T
cols = [
    "rouge1", "rouge2", "rougeL", "chrf++", "pred_words_mean",
    "lead_copy_pct", "repeat_3gram_pct", "entity_precision_source_pct",
    "pct_summaries_with_unsupported_entity", "bullets_mean", "best_bullet_rouge1_mean",
]
print("\\n", summary_df[[c for c in cols if c in summary_df.columns]].to_string())

pd.DataFrame(preds_table).to_csv(f"{OUT_ROOT}/mbart_title_free_predictions.csv", index=False)
audit = audit_sample(ids, src_text, [" ".join(b) for b in bullets_all], n=min(50, len(ids)))
pd.DataFrame(audit).to_csv(f"{OUT_ROOT}/mbart_title_free_audit_sheet.csv", index=False)

payload = {
    "experiment": "Title-Free mBART-50 LoRA (50% clean Qubee + 50% ASR-style, no title)",
    "repo_sha": REPO_SHA,
    "model_id": MBART_BASE,
    "lang_proxy": MBART_LANGUAGE,
    "seed": SEED,
    "smoke_test": SMOKE_TEST,
    "n_test": len(refs),
    "split_report": split_report,
    "train_style_counts": train_counts,
    "val_style_counts": val_counts,
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "best_val_rougeL": trainer.state.best_metric,
    "decoding": MBART_GEN_KWARGS,
    "window_tokens": WINDOW_TOKENS,
    "timings_s": timings,
    "results": results,
}
with open(f"{OUT_ROOT}/mbart_title_free_eval_results.json", "w") as f:
    json.dump(payload, f, indent=2)

print("\\nSaved artifacts to /kaggle/working:")
for fn in sorted(os.listdir(OUT_ROOT)):
    print(" -", fn)"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

kernel_metadata = {
    "id": KERNEL_ID,
    "title": "afaan-oromoo-mbart-title-free",
    "code_file": NB_PATH.name,
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}

NB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(notebook, indent=2))
META_PATH.write_text(json.dumps(kernel_metadata, indent=2) + "\n")
print(f"Created {NB_PATH} ({len(cells)} cells) and {META_PATH}")
