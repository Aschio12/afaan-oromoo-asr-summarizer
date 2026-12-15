# Teacher Requirements & Delivery Policy

**Source:** [NLP_Group_Project_Assignments.docx](./NLP_Group_Project_Assignments.docx)  
**Course:** Natural Language Processing (NLP) — Final Practical Project (Academic Year 2026)  
**Group:** Group 07

This document is our **delivery policy**. Every item below comes directly from the teacher's assignment specification and must be satisfied for final submission and live demonstration.

---

## 1. Group 07 Specification
- **Title:** Speech-to-Text & Automatic Transcript Summarizer for Afaan Oromoo Broadcasts
- **Language Focus:** Afaan Oromoo (strictly)
- **Project Objective:** Build a speech recognition and summarization pipeline that transcribes audio clips from radio/news broadcasts and produces **concise bulleted text summaries**.
- **Required Stack & Methods:**
  - **Whisper** (fine-tuned)
  - **mBART**
  - **PyTorch**
  - **Torchaudio**
  - **Streamlit** dashboard

---

## 2. Mandatory End-to-End Pipeline Stages
Every group must implement and deliver an end-to-end practical NLP pipeline covering all core stages:

| Stage | Teacher Requirement | Our Delivery Mapping |
| :--- | :--- | :--- |
| **1. Data Collection** | Scrape news archives, Telegram channels, or official repositories (BeautifulSoup, Scrapy, Telethon), and/or source local benchmarks from EthioNLP / Hugging Face. | Hugging Face benchmarks (`google/fleurs` `om_et`, `turiabu/Sagalee`, `csebuetnlp/xlsum` `oromo`) + real BBC/VOA Afaan Oromoo broadcast clips. |
| **2. Normalization & Cleaning** | Perform **Latin Qubee normalization** for Afaan Oromoo, strip noise, handle code-switching, and format text corpora. | Dedicated Qubee normalizer (`hudhaa` apostrophe standardization, noise stripping, preserving phonemic vowel/consonant length) + Torchaudio 16 kHz audio prep. |
| **3. Tokenization** | Train a custom **BPE or WordPiece tokenizer** using Hugging Face `tokenizers`, or extend vocabulary spaces of pre-trained backbones. | Custom Afaan Oromoo BPE tokenizer (`tokenizers`) + token fertility & split comparison against Whisper and mBART tokenizers. |
| **4. Fine-Tuning & Adaptation** | Execute **Parameter-Efficient Fine-Tuning (PEFT/LoRA)** or adaptation on local corpora using Hugging Face `Trainer` or PyTorch. | LoRA fine-tuning of Whisper (ASR) and mBART (summarization) with Hugging Face `Trainer` + TensorBoard logging. |
| **5. Evaluation** | Conduct quantitative evaluation (BLEU, ROUGE, chrF++, F1-Score, or Perplexity; plus WER/CER for ASR) **and** qualitative error analysis on **morphological failure cases**. | Quantitative metrics (WER/CER for ASR; ROUGE, BLEU, chrF++ for summarization) + qualitative morphological & cascade error analysis. |
| **6. System Deployment** | Deploy a functional web interface using **Streamlit** (required for Group 07), optionally connected to FastAPI or hosted on Hugging Face Spaces. | Interactive **Streamlit** dashboard for live audio upload, transcription, and bulleted summarization. |

---

## 3. Final Demonstration & Evaluation Checklist (Grading Day)
During the final presentation, the teacher requires every group to **demonstrate these live artifacts**:

- [x] **1. Data Pipeline Demo:** Live/visible **raw vs. normalized/cleaned text** comparison (showing Qubee normalization & noise stripping in action).
  - Live: `python scripts/normalization_demo.py "<any text>"` prints raw, display-mode and ASR-mode text plus any non-Latin tokens.
  - Prepared: [`figures/normalization/normalization_examples.png`](./figures/normalization/normalization_examples.png) (10 verbatim Sagalee / XL-Sum snippets and 1 synthetic broadcast-tag row).
- [x] **2. Subword Tokenizer:** Visualizing **token splits on complex Afaan Oromoo words** (custom BPE vs. pre-trained backbones).
  - `notebooks/03_bpe_tokenizer/` and `artifacts/tokenizers/afaan_oromoo_bpe_12k.json`.
- [x] **3. Training Logs:** **TensorBoard** (or Weights & Biases) training & validation loss curves from fine-tuning.
  - `artifacts/tensorboard/{whisper_lora,mbart_lora,mbart_noise_aware}`; `tensorboard --logdir artifacts/tensorboard`.
- [x] **4. Quantitative & Qualitative Evaluation:** Reported WER/CER, ROUGE/BLEU/chrF++ scores, and morphological error analysis.
  - ASR: [`ASR_RESEARCH_ANALYSIS.md`](./ASR_RESEARCH_ANALYSIS.md). Summarization: [`SUMMARIZATION_ANALYSIS.md`](./SUMMARIZATION_ANALYSIS.md) and `notebooks/16_summarizer_honest_eval/`.
- [x] **5. Live Application:** Fully interactive **Streamlit UI** for real-time instructor testing (upload/select broadcast audio $\rightarrow$ transcript $\rightarrow$ concise bulleted summary).
  - Implemented in [`app.py`](../app.py) (`streamlit run app.py`), wrapping `OromoBroadcastPipeline` in `src/pipeline.py` with `whisper_lora_om_continued` and `mbart_title_free_om` plus live Qubee normalization and tokenizer tabs.

---

## 4. Course Milestones
- **Week 1 — Research Proposal Presentation:** Objectives, methodology, benchmarks, and system architecture ([RESEARCH_PROPOSAL.md](./RESEARCH_PROPOSAL.md)).
- **Week 2 — Final System Deployment & Live Demo:** End-to-end working pipeline satisfying every item in Sections 1–3 above.
