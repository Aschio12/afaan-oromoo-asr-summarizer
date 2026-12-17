"""Streamlit dashboard for Afaan Oromoo Broadcast ASR & Summarization.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.normalize import normalize_qubee_asr, normalize_qubee_text, script_profile
from src.pipeline import (
    MBART_BASE,
    WHISPER_BASE,
    OromoBroadcastPipeline,
)

DEFAULT_WHISPER_ADAPTER = Path("artifacts/models/whisper_lora_om_continued")
DEFAULT_MBART_ADAPTER = Path("artifacts/models/mbart_title_free_om")
AFRITEVA_ADAPTER = Path("artifacts/models/afriteva_title_free_om")
FALLBACK_MBART_ADAPTER = Path("artifacts/models/mbart_lora_om")
CUSTOM_BPE_PATH = Path("artifacts/tokenizers/afaan_oromoo_bpe_12k.json")
SAMPLE_AUDIO_DIRS = [Path("data/broadcasts"), Path("data/samples"), Path("data")]
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


@st.cache_resource(show_spinner="Loading Whisper + summarizer LoRA adapters...")
def get_pipeline(whisper_dir: str, summarizer_dir: str) -> OromoBroadcastPipeline:
    """Load and cache the end-to-end ASR + summarization pipeline."""
    return OromoBroadcastPipeline(whisper_adapter=whisper_dir, summarizer_adapter=summarizer_dir)


@st.cache_resource
def get_custom_bpe(path: str):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(path)


@st.cache_resource
def get_pretrained_tokenizers():
    from transformers import MBart50TokenizerFast, WhisperTokenizerFast

    w_tok = WhisperTokenizerFast.from_pretrained(WHISPER_BASE)
    m_tok = MBart50TokenizerFast.from_pretrained(MBART_BASE)
    return w_tok, m_tok


def find_sample_clips() -> list[Path]:
    """Discover local sample broadcast clips if present."""
    clips: list[Path] = []
    seen: set[Path] = set()
    for folder in SAMPLE_AUDIO_DIRS:
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS and p.resolve() not in seen:
                clips.append(p)
                seen.add(p.resolve())
    return clips


def render_sidebar() -> tuple[str, str, int, bool]:
    st.sidebar.header("Model Configuration")
    whisper_dir = st.sidebar.text_input(
        "Whisper LoRA adapter",
        value=str(DEFAULT_WHISPER_ADAPTER),
    )
    summarizer_choices = {
        "mBART-50 Title-Free (Course Stack)": DEFAULT_MBART_ADAPTER,
        "AfriTeVa V2 Base (Oromo-Pretrained)": AFRITEVA_ADAPTER,
        "mBART-50 Title-Trained (08 Baseline)": FALLBACK_MBART_ADAPTER,
    }
    available_labels = [label for label, p in summarizer_choices.items() if p.exists()]
    if not available_labels:
        available_labels = ["mBART-50 Title-Free (Course Stack)"]
    selected_label = st.sidebar.radio(
        "Summarizer backbone",
        options=available_labels,
        help="mBART-50 satisfies the course stack; AfriTeVa V2 Base is the Oromo-pretrained research model (15.01 ROUGE-1).",
    )
    summarizer_dir = str(summarizer_choices[selected_label])
    window_tokens = st.sidebar.slider(
        "Window size (tokens)",
        min_value=120,
        max_value=400,
        value=400,
        step=20,
        help="Smaller windows (e.g. 120–200) split multi-topic clips into more bullets.",
    )
    faithfulness_rerank = st.sidebar.checkbox(
        "Faithfulness beam reranking (experimental)",
        value=False,
        help="Among 4 beam candidates, select a valid-length summary with the fewest ungrounded entities.",
    )
    entity_guard = st.sidebar.checkbox(
        "Person/title prior penalty (experimental)",
        value=False,
        help="Penalize beam candidates with ungrounded person/title priors (e.g. Abiy, Ahimad, Ministirri).",
    )
    diverse_beams = st.sidebar.checkbox(
        "Diverse beam search (experimental)",
        value=False,
        help="Use group beam search (num_beam_groups=4, diversity_penalty=0.5) so beams explore distinct openings.",
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Pipeline:** `16 kHz mono -> Whisper-small + LoRA (so proxy, 4-beam) "
        "-> Qubee normalizer -> Lead-anchored chunked summarization + entity guard`"
    )
    return whisper_dir, summarizer_dir, window_tokens, faithfulness_rerank, entity_guard, diverse_beams


def render_pipeline_tab(
    whisper_dir: str,
    mbart_dir: str,
    window_tokens: int = 400,
    faithfulness_rerank: bool = False,
    entity_guard: bool = False,
    diverse_beams: bool = False,
) -> None:
    st.subheader("Broadcast Audio -> Transcript & Bulleted Summary")
    sample_clips = find_sample_clips()

    source_options = ["Record with microphone", "Upload audio file"]
    if sample_clips:
        source_options.append("Select sample clip")

    input_mode = st.radio(
        "Audio source",
        options=source_options,
        horizontal=True,
    )

    audio_path: Path | None = None
    tmp_file_path: Path | None = None

    if input_mode == "Record with microphone":
        recorded = st.audio_input("Speak in Afaan Oromoo (click mic to record)")
        if recorded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(recorded.getvalue())
                tmp_file_path = Path(tmp.name)
            audio_path = tmp_file_path
    elif input_mode == "Upload audio file":
        uploaded = st.file_uploader(
            "Upload Afaan Oromoo broadcast audio (.wav, .mp3, .flac, .ogg, .m4a)",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
        )
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_file_path = Path(tmp.name)
            audio_path = tmp_file_path
    else:
        selected = st.selectbox(
            "Sample broadcast clip",
            options=sample_clips,
            format_func=lambda p: p.name,
        )
        audio_path = selected

    if audio_path is not None:
        if input_mode != "Record with microphone":
            st.audio(str(audio_path))
        if st.button("Transcribe & Summarize", type="primary"):
            if not Path(whisper_dir).exists() or not Path(mbart_dir).exists():
                st.error("Adapter directory not found. Check the paths in the sidebar.")
                return
            with st.spinner("Running ASR and summarization..."):
                pipe = get_pipeline(whisper_dir, mbart_dir)
                result = pipe.run(
                    audio_path,
                    window_tokens=window_tokens,
                    faithfulness_rerank=faithfulness_rerank,
                    entity_guard=entity_guard,
                    diverse_beams=diverse_beams,
                )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Audio length", f"{result.audio_seconds:.1f} s")
            c2.metric("ASR time", f"{result.timings.get('asr_s', 0):.2f} s")
            c3.metric("Summary time", f"{result.timings.get('summary_s', 0):.2f} s")
            c4.metric("Bullets", len(result.bullets))

            st.markdown("### Bulleted Summary")
            if result.bullets:
                for idx, b in enumerate(result.bullets):
                    flagged = result.flagged_entities[idx] if idx < len(result.flagged_entities) else []
                    st.markdown(f"- {b}")
                    if flagged:
                        st.warning(f"Ungrounded entity flag: {', '.join(flagged)}")
            else:
                st.info("No summary bullets generated.")

            st.markdown("### Qubee-Normalized Transcript")
            st.text_area("Transcript", value=result.transcript, height=180)

            export_text = (
                "BULLETED SUMMARY\n"
                + "\n".join(f"- {b}" for b in result.bullets)
                + "\n\nQUBEE-NORMALIZED TRANSCRIPT\n"
                + result.transcript
                + "\n"
            )
            st.download_button(
                "Download Summary & Transcript (.txt)",
                data=export_text,
                file_name=f"{audio_path.stem}_summary.txt",
                mime="text/plain",
            )

            with st.expander("Script check & window breakdown"):
                st.json(result.script_check)
                for idx, w in enumerate(result.windows, start=1):
                    st.markdown(f"**Window {idx}:** {w}")

    if tmp_file_path is not None and tmp_file_path.exists():
        tmp_file_path.unlink(missing_ok=True)


def render_normalization_tab() -> None:
    st.subheader("Qubee Orthographic Normalization (Demo #1)")
    default_text = (
        "Biyya [muuziqaa] Itoophiyaa keessaa’atti — ta’uu fi haala qabatamaa; "
        "https://bbc.com/afaanoromoo <b>Oduu</b>"
    )
    raw = st.text_area("Raw input text", value=default_text, height=120)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Display mode (`normalize_qubee_text`)**")
        st.code(normalize_qubee_text(raw), language="text")
    with col2:
        st.markdown("**ASR/eval mode (`normalize_qubee_asr`)**")
        st.code(normalize_qubee_asr(raw), language="text")
    st.markdown("**Script profile**")
    st.json(script_profile(raw))


def render_tokenizer_tab() -> None:
    st.subheader("Subword Tokenizer Fertility Comparison (Demo #2)")
    sample = st.text_input(
        "Afaan Oromoo sentence",
        value="Mootummaan naannoo Oromiyaa labsii haaraa hojiirra oolchuuf qophii xumureera.",
    )
    words = [w for w in sample.strip().split() if w]
    n_words = max(len(words), 1)

    rows: list[dict] = []
    if CUSTOM_BPE_PATH.exists():
        bpe = get_custom_bpe(str(CUSTOM_BPE_PATH))
        bpe_tokens = bpe.encode(sample).tokens
        rows.append(
            {
                "Tokenizer": "Custom Afaan Oromoo BPE (12k)",
                "Tokens": len(bpe_tokens),
                "Fertility (tok/word)": round(len(bpe_tokens) / n_words, 2),
                "Sample splits": " | ".join(bpe_tokens[:20]),
            }
        )
    else:
        st.warning(f"Custom tokenizer not found at {CUSTOM_BPE_PATH}")

    if st.checkbox("Compare against Whisper & mBART-50 pretrained tokenizers", value=False):
        with st.spinner("Loading pretrained tokenizers..."):
            w_tok, m_tok = get_pretrained_tokenizers()
        w_tokens = w_tok.tokenize(sample)
        m_tokens = m_tok.tokenize(sample)
        rows.extend(
            [
                {
                    "Tokenizer": f"mBART-50 ({MBART_BASE})",
                    "Tokens": len(m_tokens),
                    "Fertility (tok/word)": round(len(m_tokens) / n_words, 2),
                    "Sample splits": " | ".join(m_tokens[:20]),
                },
                {
                    "Tokenizer": f"Whisper ({WHISPER_BASE})",
                    "Tokens": len(w_tokens),
                    "Fertility (tok/word)": round(len(w_tokens) / n_words, 2),
                    "Sample splits": " | ".join(w_tokens[:20]),
                },
            ]
        )

    if rows:
        st.dataframe(rows, use_container_width=True)


def render_metrics_tab() -> None:
    st.subheader("Project Evaluation Summary (Demo #4)")
    st.markdown("**ASR Benchmarks (`Sagalee`)**")
    st.dataframe(
        [
            {"System": "Whisper-small zero-shot (so proxy)", "Split": "dev (n=2,387)", "WER (%)": "124.00", "CER (%)": "—"},
            {"System": "MMS-1B (orm adapter, zero-shot)", "Split": "dev (n=2,387)", "WER (%)": "42.74", "CER (%)": "9.19"},
            {"System": "Whisper-small + LoRA continued (beam=4)", "Split": "dev (n=2,387)", "WER (%)": "26.54", "CER (%)": "5.75"},
            {"System": "Whisper-small + LoRA continued (beam=4)", "Split": "test (n=1,178)", "WER (%)": "23.29", "CER (%)": "5.13"},
        ],
        use_container_width=True,
    )
    st.markdown("**Summarization Benchmarks (`XL-Sum Oromo test`, `n=757`)**")
    st.dataframe(
        [
            {"System": "mBART-50 LoRA (08, title + article)", "ROUGE-1": 19.46, "ROUGE-L": 17.69, "Lead-Copy (%)": 12.6},
            {"System": "mBART-50 LoRA (08, article only)", "ROUGE-1": 11.32, "ROUGE-L": 9.74, "Lead-Copy (%)": 55.5},
            {"System": "mBART-50 LoRA (19, title-free)", "ROUGE-1": 11.75, "ROUGE-L": 10.18, "Lead-Copy (%)": 19.95},
            {"System": "mBART-50 LoRA (19, ASR-style)", "ROUGE-1": 11.05, "ROUGE-L": 9.54, "Lead-Copy (%)": 15.32},
            {"System": "AfriTeVa V2 Base (20, title-free)", "ROUGE-1": 15.01, "ROUGE-L": 13.22, "Lead-Copy (%)": 3.43},
            {"System": "AfriTeVa V2 Base (20, ASR-style)", "ROUGE-1": 13.97, "ROUGE-L": 12.49, "Lead-Copy (%)": 3.43},
        ],
        use_container_width=True,
    )
    figs = [
        ("Continued Whisper Training Curves", Path("docs/figures/asr_research/fig5_continued_training_curves.png")),
        ("Title-Free vs. Title-Fed Summarization", Path("docs/figures/summarization/fig6_fair_comparison.png")),
        ("Opening-Sentence Copying Reduction", Path("docs/figures/summarization/fig7_title_dependence.png")),
    ]
    for title, path in figs:
        if path.exists():
            st.image(str(path), caption=title, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="Afaan Oromoo Broadcast ASR & Summarizer",
        layout="wide",
    )
    st.title("Afaan Oromoo Broadcast ASR & Summarizer")
    st.caption("Group 07 — Whisper-small + LoRA -> Qubee Normalization -> mBART-50 + LoRA")

    whisper_dir, mbart_dir, window_tokens, faithfulness_rerank, entity_guard, diverse_beams = render_sidebar()
    tab_pipe, tab_norm, tab_tok, tab_metrics = st.tabs(
        ["Broadcast Pipeline", "Qubee Normalization", "Tokenizer Comparison", "Evaluation & Figures"]
    )
    with tab_pipe:
        render_pipeline_tab(
            whisper_dir,
            mbart_dir,
            window_tokens=window_tokens,
            faithfulness_rerank=faithfulness_rerank,
            entity_guard=entity_guard,
            diverse_beams=diverse_beams,
        )
    with tab_norm:
        render_normalization_tab()
    with tab_tok:
        render_tokenizer_tab()
    with tab_metrics:
        render_metrics_tab()


if __name__ == "__main__":
    main()
