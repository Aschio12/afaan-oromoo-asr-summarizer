# Afaan Oromoo Broadcast ASR & Summarizer

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers%20%7C%20PEFT-yellow.svg)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Speech-to-Text (ASR) and Abstractive Summarization** pipeline for **Afaan Oromoo** radio and news broadcasts. The system transcribes broadcast audio with a LoRA-adapted **Whisper** model, applies **Qubee** orthographic normalization, and generates concise bulleted summaries using **mBART-50**. The whole chain runs from one entry point, `src/pipeline.py`.

---

## Architecture

```text
Broadcast Audio (.wav / .mp3)
       │
       ▼
[1. Audio Preprocessing — src/audio.py]
   • Resample (24/48 kHz → 16 kHz mono), peak-normalize, chunk ≤30s
       │
       ▼
[2. Speech-to-Text — Whisper-small + PEFT/LoRA]
   • Adapted on turiabu/Sagalee (~100h multi-dialect Oromo speech)
       │
       ▼
[3. Qubee Text Normalization — src/normalize.py]
   • Unify hudhaa apostrophes (' / ’ / ` / ʼ → ')
   • Preserve phonemic vowel length (aa, ee, ii, oo, uu) & gemination
   • Strip URLs, HTML, and non-speech broadcast tags
   • Code-switching: Ethiopic punctuation mapped, Ge'ez-script words
     transliterated to Qubee, English loanwords kept
       │
       ▼
[4. Abstractive Summarization — mBART-50 + PEFT/LoRA]
   • Fine-tuned on csebuetnlp/xlsum (oromo)
   • Transcript split into ≤400-token windows → one bullet per window,
     near-duplicate bullets removed
       │
       ▼
[Output — src/pipeline.py]
   • Transcript, bulleted summary, script check and per-stage timings
```

Run the interactive Streamlit dashboard with `streamlit run app.py`.

---

## Repository Structure

```text
afaan-oromoo-asr-summarizer/
├── artifacts/
│   ├── metrics/
│   │   ├── whisper/                    # ASR WER/CER: zero-shot, LoRA, Sagalee dev, beam, seen/unseen, test
│   │   ├── mms/                        # MMS-1B (orm) zero-shot Sagalee dev benchmark
│   │   ├── mbart/                      # Summarization ROUGE/chrF++: zero-shot, LoRA, noise-aware, title-free
│   │   ├── afriteva/                   # Title-free AfriTeVa V2 Base LoRA benchmark (Decision 19)
│   │   └── cascade/                    # Whisper → mBART error & cascade audit
│   ├── models/
│   │   ├── whisper_lora_om/            # Stage 1 Whisper-small LoRA adapter (ckpt-2000)
│   │   ├── whisper_lora_om_continued/  # Stage 1 adapter after +1,000 steps (current best, Decision 14)
│   │   ├── mbart_lora_om/              # Stage 2 mBART-50 LoRA adapter (title-trained baseline)
│   │   ├── mbart_title_free_om/        # Stage 2 mBART-50 LoRA adapter trained without titles (Decision 18)
│   │   ├── afriteva_title_free_om/     # Stage 2 AfriTeVa V2 Base LoRA adapter (title-free, Decision 19)
│   │   └── mbart_noise_aware_om/       # Experiment 1 noise-aware mBART adapter (not adopted)
│   ├── tensorboard/                    # Training curves
│   └── tokenizers/
│       └── afaan_oromoo_bpe_12k.json   # Custom 12k-vocab Afaan Oromoo BPE tokenizer
├── docs/
│   ├── DECISIONS.md                    # Empirical findings & engineering decision log
│   ├── ASR_RESEARCH_ANALYSIS.md        # Whisper error analysis with figures
│   ├── SUMMARIZATION_ANALYSIS.md       # mBART results, assumptions audit & bottlenecks with figures
│   ├── ENGINEERING_STRATEGY.md         # Prioritized improvement plan
│   ├── SYSTEM_LIMITATIONS.md           # Known limitations of the cascade
│   ├── RESEARCH_PROPOSAL.md            # Methodology, benchmarks & evaluation design
│   ├── REQUIREMENTS.md                 # Project specification & delivery checklist
│   ├── ROADMAP.md                      # 6-step execution plan
│   └── figures/                        # Plots referenced by the docs
├── notebooks/                          # Kaggle notebooks (each folder has kernel-metadata.json)
│   ├── 01_asr_eda/                     # Audio duration, splits & character audit
│   ├── 02_asr_data_prep/               # Anomaly audit & Qubee cleaning verification
│   ├── 03_bpe_tokenizer/               # Custom BPE training & token fertility analysis
│   ├── 04_whisper_baseline/            # Zero-shot Whisper WER/CER evaluation
│   ├── 05_whisper_lora_finetune/       # Whisper-small LoRA fine-tuning on Sagalee
│   ├── 05b_whisper_eval/               # Fine-tuned Whisper test evaluation
│   ├── 06_summarization_eda_prep/      # XL-Sum Oromo EDA & preprocessing
│   ├── 07_mbart_baseline/              # Zero-shot mBART-50 summarization
│   ├── 08_mbart_lora_finetune/         # mBART-50 LoRA fine-tuning (clean + ASR-style)
│   ├── 09_error_and_cascade_audit/     # Whisper error taxonomy & cascade impact
│   ├── 10_mbart_noise_aware/           # Experiment 1: noise-aware mBART training
│   ├── 11_whisper_dev_baseline/        # Whisper Sagalee dev evaluation
│   ├── 12_whisper_beam_eval/           # Beam-search decoding diagnostic
│   ├── 13_whisper_seen_unseen_eval/    # Seen vs. unseen sentence evaluation
│   ├── 14_training_throughput_bench/   # Multi-GPU training throughput benchmark
│   ├── 15_whisper_lora_continue/       # Continued Whisper LoRA training
│   ├── 16_summarizer_honest_eval/      # Title/no-title, 512/1024, bullets, entity metric, end-to-end run
│   ├── 17_whisper_test_eval/           # One-time Sagalee test scoring of the final Whisper adapter
│   ├── 18_mms_zero_shot_eval/          # Architecture comparison: MMS-1B (orm) zero-shot on Sagalee dev (42.74% WER)
│   ├── 19_mbart_title_free/            # Title-free mBART-50 LoRA training & honest test evaluation
│   └── 20_afriteva_title_free/         # Title-free AfriTeVa V2 Base LoRA training & comparison (15.01 ROUGE-1)
├── paper/                              # Research paper (LaTeX, ACL format): main.tex, references.bib, main.pdf
├── scripts/
│   ├── build_nb17.py                   # Builds notebook 17 from notebook 13's cells
│   ├── build_nb18.py                   # Builds notebook 18 from notebook 13's cells
│   └── normalization_demo.py           # Raw vs. normalized text demo (CLI + CSV/PNG examples)
├── src/
│   ├── __init__.py
│   ├── audio.py                        # 16 kHz mono resampling & ≤30s chunking
│   ├── normalize.py                    # Qubee normalizer (text & ASR modes, code-switching)
│   ├── pipeline.py                     # Audio → Whisper → normalize → bulleted mBART summary
│   └── summary_metrics.py              # Entity faithfulness metric & manual-audit sheet
├── app.py                              # Streamlit dashboard
├── LICENSE
├── README.md
└── requirements.txt
```

### Notebooks

Every notebook was run on Kaggle (2× T4).

| Notebook | What it shows |
| :--- | :--- |
| [01_asr_eda](notebooks/01_asr_eda/01_asr_eda.ipynb) | Audio duration, splits & character audit |
| [02_asr_data_prep](notebooks/02_asr_data_prep/02_asr_data_prep.ipynb) | Anomaly audit & Qubee cleaning |
| [03_bpe_tokenizer](notebooks/03_bpe_tokenizer/03_bpe_tokenizer.ipynb) | Custom BPE & token fertility |
| [04_whisper_baseline](notebooks/04_whisper_baseline/04_whisper_baseline.ipynb) | Zero-shot Whisper WER/CER |
| [05_whisper_lora_finetune](notebooks/05_whisper_lora_finetune/05_whisper_lora_finetune.ipynb) | Whisper-small LoRA fine-tuning |
| [05b_whisper_eval](notebooks/05b_whisper_eval/05b_whisper_eval.ipynb) | Fine-tuned Whisper test evaluation |
| [06_summarization_eda_prep](notebooks/06_summarization_eda_prep/06_summarization_eda_prep.ipynb) | XL-Sum Oromo EDA & preprocessing |
| [07_mbart_baseline](notebooks/07_mbart_baseline/07_mbart_baseline.ipynb) | Zero-shot mBART-50 summarization |
| [08_mbart_lora_finetune](notebooks/08_mbart_lora_finetune/08_mbart_lora_finetune.ipynb) | mBART-50 LoRA fine-tuning |
| [09_error_and_cascade_audit](notebooks/09_error_and_cascade_audit/09_error_and_cascade_audit.ipynb) | Whisper error taxonomy & cascade impact |
| [10_mbart_noise_aware](notebooks/10_mbart_noise_aware/10_mbart_noise_aware.ipynb) | Noise-aware mBART training |
| [11_whisper_dev_baseline](notebooks/11_whisper_dev_baseline/11_whisper_dev_baseline.ipynb) | Whisper on full Sagalee dev |
| [12_whisper_beam_eval](notebooks/12_whisper_beam_eval/12_whisper_beam_eval.ipynb) | Beam-search decoding diagnostic |
| [13_whisper_seen_unseen_eval](notebooks/13_whisper_seen_unseen_eval/13_whisper_seen_unseen_eval.ipynb) | Seen vs. unseen sentence WER |
| [14_training_throughput_bench](notebooks/14_training_throughput_bench/14_training_throughput_bench.ipynb) | Multi-GPU throughput benchmark |
| [15_whisper_lora_continue](notebooks/15_whisper_lora_continue/15_whisper_lora_continue.ipynb) | Continued LoRA training (current best, `26.54%` dev WER) |

---

## Datasets & Benchmarks

| Stage | Dataset | Split Sizes | Role |
| :--- | :--- | :--- | :--- |
| **ASR Training** | [`turiabu/Sagalee`](https://huggingface.co/datasets/turiabu/Sagalee) | 50,008 train / 2,387 dev / 1,178 test | Domain & acoustic adaptation (~100h, 24 kHz → 16 kHz) |
| **ASR External Eval** | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (`om_et`) | 1,701 train / 19 val / 41 test | Standardized zero-shot vs. fine-tuned WER / CER |
| **Summarization** | [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum) (`oromo`) | 6,063 train / 757 val / 757 test | BBC Afaan Oromoo abstractive news summarization |

### Evaluation Results *(In Progress)*

| Model / Stage | Dataset | Metric | Score |
| :--- | :--- | :--- | :--- |
| Whisper-small (Zero-Shot) | `Sagalee` test (`n=1,178`) | WER / CER | **236.00%** / **102.84%** *(script mismatch)* |
| Whisper-small (Zero-Shot) | `FLEURS` `om_et` test (`n=41`) | WER / CER | **150.42%** / **86.62%** *(script mismatch)* |
| Whisper-small + LoRA (`ckpt-2000`) | `Sagalee` test (`n=1,178`) | WER / CER | **27.77%** / **5.99%** |
| Whisper-small + LoRA (continued, 4 beams, current best) | `Sagalee` test (`n=1,178`) | WER / CER | **23.29%** / **5.13%** |
| Whisper-small + LoRA (`ckpt-2000`) | `FLEURS` `om_et` test (`n=41`) | WER / CER | **68.68%** / **19.66%** |
| mBART-50 (Zero-Shot, Clean) | `XL-Sum` `oromo` test (`n=757`) | ROUGE-1 / ROUGE-L / chrF++ | 0.55 / 0.54 / 8.73 |
| mBART-50 + LoRA (Clean) | `XL-Sum` `oromo` test (`n=757`) | ROUGE-1 / ROUGE-L / chrF++ | **18.04** / **16.32** / **23.53** |
| mBART-50 + LoRA (ASR-Style) | `XL-Sum` `oromo` test (`n=757`) | ROUGE-1 / ROUGE-L / chrF++ | **16.83** / **14.83** / **23.68** |

---

## Quickstart

```bash
git clone https://github.com/BemnetMussa/afaan-oromoo-asr-summarizer.git
cd afaan-oromoo-asr-summarizer
pip install -r requirements.txt
```

### Example: Qubee Normalization

```python
from src.normalize import normalize_qubee_text, normalize_qubee_asr

raw = "Ka’uun fi dandaʼan: [muuziqaa] https://bbc.com/afaanoromoo ‘addunyaa’"
print(normalize_qubee_text(raw))
# -> Ka'uun fi danda'an: 'addunyaa'

print(normalize_qubee_asr(raw))
# -> ka'uun fi danda'an addunyaa
```

### Example: Raw vs. Normalized Demo

```bash
python scripts/normalization_demo.py "ሰዓት 3:00 [muuziqaa] Ka’uun fi dandaʼan"
python scripts/normalization_demo.py --examples docs/figures/normalization
```

### Example: Audio → Bulleted Summary

```python
from src.pipeline import OromoBroadcastPipeline

pipe = OromoBroadcastPipeline("artifacts/models/whisper_lora_om_continued", "artifacts/models/mbart_lora_om")
result = pipe.run("broadcast.wav")
print(result.transcript)
print(result.summary)   # one "• " bullet per transcript window
```
