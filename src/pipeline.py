"""End-to-end Afaan Oromoo broadcast pipeline: audio -> transcript -> bulleted summary.

Stages:
1. ``src.audio``: Torchaudio load, 16 kHz mono, <=30 s segments.
2. Whisper-small + LoRA (``language="so"`` proxy, ``num_beams=4``) per segment.
3. ``normalize_qubee_asr`` on each segment.
4. Chunk-then-summarize: consecutive segments are grouped into windows of at most
   ``WINDOW_TOKENS`` mBART tokens; each window is summarized into one sentence by
   mBART-50 + LoRA with guarded decoding, and each sentence becomes one bullet.

The summarizer never receives a title: broadcasts have none.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import torch

from .audio import TARGET_SAMPLE_RATE, chunk_waveform, load_and_resample
from .normalize import normalize_qubee_asr, normalize_qubee_text, script_profile
from .summary_metrics import (
    PREFIX_LEN,
    _subtoken_in_source,
    entity_precision_source,
    ungrounded_capitalized_tokens,
    ungrounded_person_title_priors,
    unsupported_entities,
)

WHISPER_BASE = "openai/whisper-small"
WHISPER_LANGUAGE = "so"
WHISPER_GEN_KWARGS = {"num_beams": 4, "max_new_tokens": 225}

MBART_BASE = "facebook/mbart-large-50-many-to-many-mmt"
AFRITEVA_BASE = "castorini/afriteva_v2_base"
MBART_LANGUAGE = "sw_KE"
MBART_MAX_INPUT_TOKENS = 512

# Audited and pinned Hugging Face group-beam-search custom_generate revision
# (transformers-community/group-beam-search @ 2feaa48c7b74a921ee82201feebea7d5d5e72391).
DIVERSE_BEAM_CUSTOM_GENERATE = "transformers-community/group-beam-search"
DIVERSE_BEAM_REVISION = "2feaa48c7b74a921ee82201feebea7d5d5e72391"
MBART_GEN_KWARGS = {
    "num_beams": 4,
    "no_repeat_ngram_size": 3,
    "repetition_penalty": 1.2,
    "max_new_tokens": 96,
}

# Must stay under the 512-token input length the mBART adapter was trained with.
WINDOW_TOKENS = 400
# A trailing window shorter than this is merged into the previous one when it fits.
MIN_WINDOW_TOKENS = 120
DUPLICATE_JACCARD = 0.6


def _default_dtype(device: str) -> torch.dtype:
    return torch.float16 if device == "cuda" else torch.float32


def load_whisper(adapter_dir: str | Path, device: str = "cuda", dtype: torch.dtype | None = None):
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    dtype = dtype or _default_dtype(device)
    processor = WhisperProcessor.from_pretrained(WHISPER_BASE, language=WHISPER_LANGUAGE, task="transcribe")
    base = WhisperForConditionalGeneration.from_pretrained(WHISPER_BASE, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    model.generation_config.language = WHISPER_LANGUAGE
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=WHISPER_LANGUAGE, task="transcribe"
    )
    model.eval()
    return processor, model


def _detect_summarizer_base(adapter_dir: str | Path) -> str:
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base = cfg.get("base_model_name_or_path", "")
        if base:
            return base
    return AFRITEVA_BASE if "afriteva" in str(adapter_dir).lower() else MBART_BASE


def load_summarizer(adapter_dir: str | Path, device: str = "cuda", dtype: torch.dtype | None = None):
    """Load either an mBART-50 or AfriTeVa V2 LoRA summarization adapter."""
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, MBart50TokenizerFast, MBartForConditionalGeneration

    base_id = _detect_summarizer_base(adapter_dir)
    if "mbart" in base_id.lower():
        dtype = dtype or _default_dtype(device)
        tokenizer = MBart50TokenizerFast.from_pretrained(base_id, src_lang=MBART_LANGUAGE, tgt_lang=MBART_LANGUAGE)
        base = MBartForConditionalGeneration.from_pretrained(base_id, torch_dtype=dtype)
    else:
        # T5/AfriTeVa overflows in fp16 on T4; keep fp32 on CUDA.
        tokenizer = AutoTokenizer.from_pretrained(base_id)
        base = AutoModelForSeq2SeqLM.from_pretrained(base_id, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    model.eval()
    return tokenizer, model


def load_mbart(adapter_dir: str | Path, device: str = "cuda", dtype: torch.dtype | None = None):
    """Backward-compatible alias for ``load_summarizer``."""
    return load_summarizer(adapter_dir, device=device, dtype=dtype)


@torch.no_grad()
def transcribe_segments(
    segments: Sequence[torch.Tensor],
    processor,
    model,
    batch_size: int = 8,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> list[str]:
    """Transcribe <=30 s waveform segments; returns one ``normalize_qubee_asr`` string per segment."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    texts: list[str] = []
    for i in range(0, len(segments), batch_size):
        batch = [s.cpu().numpy() for s in segments[i : i + batch_size]]
        feats = processor.feature_extractor(batch, sampling_rate=sample_rate, return_tensors="pt").input_features
        gen_ids = model.generate(input_features=feats.to(device, dtype=dtype), **WHISPER_GEN_KWARGS)
        texts.extend(normalize_qubee_asr(t) for t in processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True))
    return texts


def split_into_windows(
    segments: Sequence[str],
    count_tokens: Callable[[str], int],
    max_tokens: int = WINDOW_TOKENS,
    min_tokens: int = MIN_WINDOW_TOKENS,
) -> list[str]:
    """Group consecutive text segments into windows of at most ``max_tokens``.

    Segments longer than ``max_tokens`` are split on word boundaries. Input text may be
    unpunctuated (Whisper output), so segment and word boundaries are the only cut points.
    """
    pieces: list[str] = []
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        if count_tokens(seg) <= max_tokens:
            pieces.append(seg)
            continue
        words, cur = seg.split(), []
        for w in words:
            if cur and count_tokens(" ".join(cur + [w])) > max_tokens:
                pieces.append(" ".join(cur))
                cur = []
            cur.append(w)
        if cur:
            pieces.append(" ".join(cur))

    windows: list[str] = []
    for piece in pieces:
        if windows and count_tokens(windows[-1] + " " + piece) <= max_tokens:
            windows[-1] = windows[-1] + " " + piece
        else:
            windows.append(piece)
    if len(windows) > 1 and count_tokens(windows[-1]) < min_tokens:
        merged = windows[-2] + " " + windows[-1]
        merge_cap = MBART_MAX_INPUT_TOKENS if max_tokens >= WINDOW_TOKENS else max_tokens
        if count_tokens(merged) <= merge_cap:
            windows[-2:] = [merged]
    return windows


def _word_set(text: str) -> set[str]:
    return set(normalize_qubee_asr(text).split())


def dedupe_bullets(bullets: Sequence[str], threshold: float = DUPLICATE_JACCARD) -> list[str]:
    """Drop bullets whose word-set Jaccard similarity with an earlier bullet is >= ``threshold``."""
    kept: list[str] = []
    kept_sets: list[set[str]] = []
    for b in bullets:
        ws = _word_set(b)
        if not ws:
            continue
        if any(len(ws & k) / len(ws | k) >= threshold for k in kept_sets):
            continue
        kept.append(b)
        kept_sets.append(ws)
    return kept


def _tidy_bullet(text: str) -> str:
    text = normalize_qubee_text(text).strip(" -•*")
    return text[:1].upper() + text[1:] if text else text


def _lead_anchor(window_one: str, max_words: int = 24) -> str:
    """Extract a compact opening context from window 1 for subsequent chunks."""
    words = window_one.split()
    return " ".join(words[:max_words])


def select_faithful_candidate(
    source: str,
    candidates: Sequence[str],
    min_words: int = 4,
    min_length_ratio: float = 0.5,
    max_source_copy_ratio: float = 0.85,
    entity_guard: bool = False,
) -> str:
    """Pick the most grounded beam candidate without rewarding omissions or heavy copying.

    ``min_required`` is computed relative to ``candidates[0]`` (the top beam's word
    count), not ``source`` length, so valid short summaries are never rejected simply
    because the source transcript is long. Candidates that copy >``max_source_copy_ratio``
    of their unique words verbatim from ``source`` are ranked behind abstractive grounded
    candidates. When ``entity_guard`` is True, candidates with ungrounded person-name or
    institutional-title priors (e.g. ``Abiy``, ``Ahimad``, ``Ministirri``) are penalized
    before general ungrounded capitalised tokens.
    """
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]

    top_words = len(normalize_qubee_asr(candidates[0]).split())
    min_required = min(top_words, min_words) if top_words < min_words else max(min_words, int(top_words * min_length_ratio))
    src_tokens = set(normalize_qubee_asr(source).split())

    scored: list[tuple[int, int, bool, int, int, str]] = []
    for rank, cand in enumerate(candidates):
        cand_norm_words = normalize_qubee_asr(cand).split()
        if len(cand_norm_words) < min_required:
            continue
        unique_cand = set(cand_norm_words)
        copy_ratio = len(unique_cand & src_tokens) / max(1, len(unique_cand))
        is_heavy_copy = copy_ratio > max_source_copy_ratio
        prior_cnt = len(ungrounded_person_title_priors(source, cand)) if entity_guard else 0
        ungrounded_cnt = len(ungrounded_capitalized_tokens(source, cand))
        grounded_overlap = len({w for w in unique_cand if len(w) >= 3} & src_tokens)
        scored.append((prior_cnt, ungrounded_cnt, is_heavy_copy, -grounded_overlap, rank, cand))

    if not scored:
        return candidates[0]
    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    return scored[0][5]


# Each entry: (supported_stem_prefixes, surface_forms)
# Any normalized 5-letter prefix (or exact token for <5-char stems like "abiy")
# present in the source unlocks the entire morphological/spelling family.
# Contextual abbreviation: "mm abiy" / "mm abiyy" in source unlocks Ministirri/Muummee.
PRIOR_PHRASE_FAMILIES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("minis",),
        (
            "Ministirri",
            "Ministirrii",
            "Ministeerri",
            "Ministeera",
            "Ministira",
            "Ministeer",
            "Ministir",
        ),
    ),
    (
        ("pirez", "piree"),
        (
            "Pirezidaantiin",
            "Pirezidaantii",
            "Pirezidantiin",
            "Pirezidantii",
            "Pireezidaantiin",
            "Pireezidaantii",
            "Pireezidantiin",
            "Pireezidantii",
            "Pirezidaant",
        ),
    ),
    (
        ("muumm", "mumme"),
        ("Muummee", "Muummeen", "Mummee", "Mummen"),
    ),
    (
        ("kanti",),
        ("Kantiibaan", "Kantiibaa", "Kantiiban"),
    ),
    (
        ("komis",),
        ("Komishinarri", "Komishinii", "Komishiniin", "Komishinara"),
    ),
    (
        ("bulch",),
        ("Bulchaan", "Bulchiinsa", "Bulchiinsi", "Bulchiinsaa"),
    ),
    (
        ("hogga", "hoogg"),
        ("Hogganaan", "Hogganaa", "Hoogganaan", "Hoogganaa"),
    ),
    (
        ("aanga",),
        ("Aangawaan", "Aangawoota", "Aangawoonni"),
    ),
    (
        ("daare",),
        ("Daarektarri", "Daarektara", "Daarektar"),
    ),
    (
        ("abiy", "abiyy"),
        ("Abiy", "Abiyyi", "Abiyyin", "Abiyyiin"),
    ),
    (
        ("ahima", "ahmad", "ahmed"),
        ("Ahimad", "Ahmad", "Ahmed"),
    ),
    (
        ("doona", "donal"),
        ("Doonaald", "Donald"),
    ),
    (
        ("tiraa", "trump"),
        ("Tiraamp", "Tiraampi", "Tiraampii", "Trump"),
    ),
)

_MM_CONTEXT_HEADS = ("abiy", "abiyy")
_MM_UNLOCKED_STEMS = frozenset({"minis", "muumm", "mumme"})


def _has_contextual_mm_abbreviation(src_word_list: Sequence[str]) -> bool:
    """Return True only when 'mm' appears immediately before a PM name cue (e.g. 'MM Abiy')."""
    for idx in range(len(src_word_list) - 1):
        if src_word_list[idx] == "mm" and any(src_word_list[idx + 1].startswith(h) for h in _MM_CONTEXT_HEADS):
            return True
    return False

try:
    from transformers import LogitsProcessor as _LogitsProcessorBase
except ImportError:  # pragma: no cover - allows importing src.pipeline without transformers
    class _LogitsProcessorBase:  # type: ignore[no-redef]
        pass


class _TrieNode:
    __slots__ = ("children", "blocked_ids")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.blocked_ids: list[int] = []


def _insert_phrase_ids(root: _TrieNode, ids: Sequence[int]) -> None:
    if not ids:
        return
    node = root
    for tok_id in ids[:-1]:
        child = node.children.get(tok_id)
        if child is None:
            child = _TrieNode()
            node.children[tok_id] = child
        node = child
    last_id = int(ids[-1])
    if last_id not in node.blocked_ids:
        node.blocked_ids.append(last_id)


def _is_whole_word_single_token(tokenizer, token_id: int, surface_form: str) -> bool:
    """Only allow root-level blocking for a 1-token phrase when it decodes to the full word."""
    if not hasattr(tokenizer, "decode"):
        return True
    decoded = normalize_qubee_asr(tokenizer.decode([token_id], skip_special_tokens=True))
    target = normalize_qubee_asr(surface_form)
    return bool(decoded) and decoded == target


class SourceGatedEntityLogitsProcessor(_LogitsProcessorBase):
    """Continuation-aware, phrase-level suppression of unsupported person/title priors.

    For each source document in a batch, unsupported prior families are determined via
    normalized 5-letter prefix matching (preserving Oromo morphological/spelling variants).
    Surface forms are compiled into a per-sample token-ID trie so only the completing token
    of an unsupported phrase is masked (``-inf``), never individual subword prefixes globally.
    """

    def __init__(
        self,
        sources: Sequence[str],
        tokenizer,
        num_beams: int = 1,
        prior_families: Sequence[tuple[tuple[str, ...], tuple[str, ...]]] = PRIOR_PHRASE_FAMILIES,
    ) -> None:
        self.num_beams = max(1, int(num_beams))
        self.prior_families = prior_families
        self._tries: list[_TrieNode] = []
        self._max_depths: list[int] = []

        # Cache tokenized forms per surface string across the batch.
        encoded_cache: dict[str, tuple[tuple[int, ...], ...]] = {}
        for _, forms in prior_families:
            for form in forms:
                if form in encoded_cache:
                    continue
                seqs: list[tuple[int, ...]] = []
                for variant in (form, f" {form}"):
                    ids = tuple(int(t) for t in tokenizer.encode(variant, add_special_tokens=False))
                    if not ids:
                        continue
                    if len(ids) == 1 and not _is_whole_word_single_token(tokenizer, ids[0], form):
                        continue
                    if ids not in seqs:
                        seqs.append(ids)
                encoded_cache[form] = tuple(seqs)

        for src in sources:
            src_word_list = normalize_qubee_asr(src).split()
            src_tokens = set(src_word_list)
            src_prefixes = {t[:PREFIX_LEN] for t in src_tokens if len(t) >= PREFIX_LEN}
            mm_title_supported = _has_contextual_mm_abbreviation(src_word_list)
            root = _TrieNode()
            max_depth = 0
            for stem_prefixes, forms in prior_families:
                if any(_subtoken_in_source(p, src_tokens, src_prefixes) for p in stem_prefixes):
                    continue
                if mm_title_supported and any(p in _MM_UNLOCKED_STEMS for p in stem_prefixes):
                    continue
                for form in forms:
                    for seq in encoded_cache[form]:
                        _insert_phrase_ids(root, seq)
                        if len(seq) > max_depth:
                            max_depth = len(seq)
            self._tries.append(root)
            self._max_depths.append(max_depth)

    def _blocked_for_row(self, src_idx: int, row_ids: Sequence[int]) -> list[int]:
        root = self._tries[src_idx]
        max_depth = self._max_depths[src_idx]
        if max_depth == 0:
            return []
        blocked: list[int] = list(root.blocked_ids)
        max_prefix = min(len(row_ids), max_depth - 1)
        for length in range(1, max_prefix + 1):
            node = root
            matched = True
            for tok_id in row_ids[-length:]:
                node = node.children.get(int(tok_id))
                if node is None:
                    matched = False
                    break
            if matched and node.blocked_ids:
                blocked.extend(node.blocked_ids)
        return blocked

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self._tries:
            return scores
        n_rows = int(input_ids.shape[0])
        n_src = len(self._tries)
        beams_per_item = max(1, n_rows // n_src) if n_rows % n_src == 0 else self.num_beams
        for row_idx in range(n_rows):
            src_idx = min(n_src - 1, row_idx // beams_per_item)
            if self._max_depths[src_idx] == 0:
                continue
            blocked = self._blocked_for_row(src_idx, input_ids[row_idx].tolist())
            if blocked:
                scores[row_idx, blocked] = float("-inf")
        return scores


def _resolve_diverse_generate_fn(model, allow_remote: bool = False):
    """Load the pinned ``group-beam-search`` custom generate callable when supported."""
    if not allow_remote or not hasattr(model, "load_custom_generate"):
        return None
    return model.load_custom_generate(
        DIVERSE_BEAM_CUSTOM_GENERATE,
        trust_remote_code=True,
        revision=DIVERSE_BEAM_REVISION,
    )


def _generate_with_diverse_fallback(model, enc, gen_kwargs: dict, strict_diverse: bool = False):
    """Run ``model.generate`` with optional strict enforcement or fallback for diverse beams."""
    try:
        return model.generate(**enc, **gen_kwargs)
    except (TypeError, ValueError, OSError) as exc:
        if "num_beam_groups" not in gen_kwargs:
            raise
        if strict_diverse:
            raise RuntimeError(
                f"Strict diverse beam search failed ({exc}); refusing silent fallback to standard beam search."
            ) from exc
        warnings.warn(
            f"Diverse beam search unsupported by installed transformers/model ({exc}); "
            "falling back to standard beam search.",
            RuntimeWarning,
            stacklevel=2,
        )
        fallback_kwargs = {
            k: v
            for k, v in gen_kwargs.items()
            if k not in ("num_beam_groups", "diversity_penalty", "custom_generate")
        }
        return model.generate(**enc, **fallback_kwargs)


@torch.no_grad()
def summarize_texts(
    texts: Sequence[str],
    tokenizer,
    model,
    batch_size: int = 8,
    max_input_tokens: int = MBART_MAX_INPUT_TOKENS,
    task_prefix: str = "",
    faithfulness_rerank: bool = False,
    entity_guard: bool = False,
    source_entity_suppression: bool = False,
    diverse_beams: bool = False,
    diversity_penalty: float = 0.5,
    trust_diverse_remote_code: bool = False,
    strict_diverse: bool = False,
) -> list[str]:
    """One guarded-decoding summary per input text (supports mBART-50 and AfriTeVa V2).

    When ``faithfulness_rerank`` or ``entity_guard`` is True and ``num_beams > 1``,
    returns all beam candidates and selects the highest-scoring beam via
    ``select_faithful_candidate``. When ``diverse_beams`` is True, enables group beam
    search (``num_beam_groups=num_beams``, ``diversity_penalty``); pass
    ``trust_diverse_remote_code=True`` to use the pinned ``group-beam-search``
    implementation on transformers >=4.50, and ``strict_diverse=True`` to forbid
    silent fallback to standard beam search. All experimental flags default to False.
    """
    device = next(model.parameters()).device
    gen_kwargs = dict(MBART_GEN_KWARGS)
    if hasattr(tokenizer, "lang_code_to_id") and MBART_LANGUAGE in tokenizer.lang_code_to_id:
        gen_kwargs["forced_bos_token_id"] = tokenizer.lang_code_to_id[MBART_LANGUAGE]

    num_beams = int(gen_kwargs.get("num_beams", 1))
    if diverse_beams and num_beams > 1:
        gen_kwargs["num_beam_groups"] = num_beams
        gen_kwargs["diversity_penalty"] = diversity_penalty
        custom_fn = _resolve_diverse_generate_fn(model, allow_remote=trust_diverse_remote_code)
        if custom_fn is not None:
            gen_kwargs["custom_generate"] = custom_fn
        elif strict_diverse and hasattr(model, "load_custom_generate") and not trust_diverse_remote_code:
            raise RuntimeError("strict_diverse=True requires trust_diverse_remote_code=True on this transformers version.")

    n_ret = num_beams if ((faithfulness_rerank or entity_guard) and num_beams > 1) else 1
    if n_ret > 1:
        gen_kwargs["num_return_sequences"] = n_ret

    out: list[str] = []
    prefixed = [f"{task_prefix}{t}" if task_prefix else t for t in texts]
    for i in range(0, len(prefixed), batch_size):
        batch_src = list(texts[i : i + batch_size])
        batch_in = list(prefixed[i : i + batch_size])
        enc = tokenizer(
            batch_in,
            max_length=max_input_tokens,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        batch_gen_kwargs = dict(gen_kwargs)
        if source_entity_suppression:
            proc = SourceGatedEntityLogitsProcessor(batch_src, tokenizer, num_beams=num_beams)
            try:
                from transformers import LogitsProcessorList

                batch_gen_kwargs["logits_processor"] = LogitsProcessorList([proc])
            except ImportError:  # pragma: no cover
                batch_gen_kwargs["logits_processor"] = [proc]
        gen = _generate_with_diverse_fallback(model, enc, batch_gen_kwargs, strict_diverse=strict_diverse)
        decoded = [normalize_qubee_text(s) for s in tokenizer.batch_decode(gen, skip_special_tokens=True)]
        if n_ret == 1:
            out.extend(decoded)
        else:
            for idx, src_text in enumerate(batch_src):
                cands = decoded[idx * n_ret : (idx + 1) * n_ret]
                out.append(select_faithful_candidate(src_text, cands, entity_guard=entity_guard))
    return out


def summarize_bullets_batch(
    documents: Sequence[str | Sequence[str]],
    tokenizer,
    model,
    max_tokens: int = WINDOW_TOKENS,
    batch_size: int = 8,
    anchor_lead_context: bool = True,
    task_prefix: str = "",
    faithfulness_rerank: bool = False,
    entity_guard: bool = False,
    source_entity_suppression: bool = False,
    diverse_beams: bool = False,
    diversity_penalty: float = 0.5,
    trust_diverse_remote_code: bool = False,
    strict_diverse: bool = False,
) -> list[tuple[list[str], list[str]]]:
    """Chunk-then-summarize many documents, batching windows across documents.

    When ``anchor_lead_context`` is True, chunks 2+ receive a short opening anchor
    from chunk 1 so entity references remain grounded across window boundaries.
    Returns one ``(bullets, windows)`` per document.
    """
    count = lambda t: len(tokenizer(t, add_special_tokens=True)["input_ids"])
    eff_min_tokens = min(MIN_WINDOW_TOKENS, max(1, max_tokens // 2))
    per_doc = [
        split_into_windows([d] if isinstance(d, str) else d, count, max_tokens=max_tokens, min_tokens=eff_min_tokens)
        for d in documents
    ]
    flat: list[str] = []
    for ws in per_doc:
        if anchor_lead_context and len(ws) > 1:
            anchor = _lead_anchor(ws[0])
            flat.append(ws[0])
            flat.extend(f"{anchor}. {w}" for w in ws[1:])
        else:
            flat.extend(ws)
    summaries = summarize_texts(
        flat,
        tokenizer,
        model,
        batch_size=batch_size,
        task_prefix=task_prefix,
        faithfulness_rerank=faithfulness_rerank,
        entity_guard=entity_guard,
        source_entity_suppression=source_entity_suppression,
        diverse_beams=diverse_beams,
        diversity_penalty=diversity_penalty,
        trust_diverse_remote_code=trust_diverse_remote_code,
        strict_diverse=strict_diverse,
    )
    out, i = [], 0
    for ws in per_doc:
        out.append((dedupe_bullets([_tidy_bullet(s) for s in summaries[i : i + len(ws)]]), ws))
        i += len(ws)
    return out


def summarize_bullets(
    segments: str | Sequence[str],
    tokenizer,
    model,
    max_tokens: int = WINDOW_TOKENS,
    batch_size: int = 8,
    anchor_lead_context: bool = True,
    task_prefix: str = "",
    faithfulness_rerank: bool = False,
    entity_guard: bool = False,
    source_entity_suppression: bool = False,
    diverse_beams: bool = False,
    diversity_penalty: float = 0.5,
    trust_diverse_remote_code: bool = False,
    strict_diverse: bool = False,
) -> tuple[list[str], list[str]]:
    """Chunk-then-summarize one document. Returns ``(bullets, windows)``; one bullet per window after de-duplication."""
    return summarize_bullets_batch(
        [segments],
        tokenizer,
        model,
        max_tokens=max_tokens,
        batch_size=batch_size,
        anchor_lead_context=anchor_lead_context,
        task_prefix=task_prefix,
        faithfulness_rerank=faithfulness_rerank,
        entity_guard=entity_guard,
        source_entity_suppression=source_entity_suppression,
        diverse_beams=diverse_beams,
        diversity_penalty=diversity_penalty,
        trust_diverse_remote_code=trust_diverse_remote_code,
        strict_diverse=strict_diverse,
    )[0]


def format_bullets(bullets: Sequence[str]) -> str:
    return "\n".join(f"• {b}" for b in bullets)


@dataclass
class PipelineResult:
    segments: list[str]
    transcript: str
    windows: list[str]
    bullets: list[str]
    script_check: dict
    audio_seconds: float
    timings: dict = field(default_factory=dict)
    flagged_entities: list[list[str]] = field(default_factory=list)
    entity_audit: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        return format_bullets(self.bullets)


class OromoBroadcastPipeline:
    """Holds both models; ``run(audio_path)`` returns transcript and bulleted summary."""

    def __init__(
        self,
        whisper_adapter: str | Path,
        mbart_adapter: str | Path | None = None,
        device: str | None = None,
        summarizer_adapter: str | Path | None = None,
    ):
        adapter = summarizer_adapter or mbart_adapter
        if adapter is None:
            raise ValueError("Provide summarizer_adapter (or mbart_adapter).")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.w_processor, self.w_model = load_whisper(whisper_adapter, self.device)
        self.m_tokenizer, self.m_model = load_summarizer(adapter, self.device)

    def run(
        self,
        audio_path: str | Path,
        window_tokens: int = WINDOW_TOKENS,
        faithfulness_rerank: bool = False,
        entity_guard: bool = False,
        source_entity_suppression: bool = False,
        diverse_beams: bool = False,
        diversity_penalty: float = 0.5,
    ) -> PipelineResult:
        t0 = time.time()
        waveform, sr = load_and_resample(audio_path)
        audio_segments = chunk_waveform(waveform, sr)
        t1 = time.time()
        texts = transcribe_segments(audio_segments, self.w_processor, self.w_model)
        t2 = time.time()
        bullets, windows = summarize_bullets(
            texts,
            self.m_tokenizer,
            self.m_model,
            max_tokens=window_tokens,
            faithfulness_rerank=faithfulness_rerank,
            entity_guard=entity_guard,
            source_entity_suppression=source_entity_suppression,
            diverse_beams=diverse_beams,
            diversity_penalty=diversity_penalty,
        )
        t3 = time.time()
        transcript = " ".join(t for t in texts if t)
        flagged = [ungrounded_capitalized_tokens(transcript, b) for b in bullets]
        audit = entity_precision_source([transcript], [" ".join(bullets)]) if bullets else {}
        return PipelineResult(
            segments=texts,
            transcript=transcript,
            windows=windows,
            bullets=bullets,
            script_check=script_profile(transcript),
            audio_seconds=round(waveform.numel() / sr, 1),
            timings={"audio_s": round(t1 - t0, 2), "asr_s": round(t2 - t1, 2), "summary_s": round(t3 - t2, 2)},
            flagged_entities=flagged,
            entity_audit=audit,
        )
