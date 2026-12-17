"""Faithfulness diagnostics for Afaan Oromoo summaries.

``entity_precision_source`` adapts the precision-source metric of Nan et al. (EACL 2021):
the share of named entities in a summary that can be found in the source. Afaan Oromoo
has no off-the-shelf NER, so entities are approximated as runs of capitalised tokens, and
a token matches the source when it shares a 5-letter prefix with a source token, which
absorbs case suffixes (``Itoophiyaa`` / ``Itoophiyaan`` / ``Itoophiyaatti``).

The capitalisation heuristic only works on cased summaries; scores on lowercased
(ASR-style) outputs are not meaningful.
"""

from __future__ import annotations

import random
import re
from typing import Sequence

from .normalize import normalize_qubee_asr

PREFIX_LEN = 5
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_STRIP = ".,:;!?\"'()[]{}"

# Oromo institutional roles/titles that frequently appear as sentence-initial
# hallucinated priors (e.g., "Ministirri...", "Pirezidaantiin..."). Ordinary
# sentence-initial words (e.g., "Ibsi", "Tajaajilii", "Dhorka") are excluded.
_INSTITUTIONAL_TITLE_PREFIXES = (
    "minis",  # Ministirri / Ministeerri / Ministeera
    "pirez",  # Pirezidaantiin / Pirezidaantii
    "muumm",  # Muummeen / Muummee
    "kanti",  # Kantiibaan / Kantiibaa
    "komis",  # Komishinarri / Komishinii
    "bulch",  # Bulchaan / Bulchiinsa
    "hogga",  # Hogganaan / Hogganaa
    "aanga",  # Aangawaan / Aangawoota
    "daare",  # Daarektarri / Daarektara
)

# High-frequency XL-Sum person-name priors observed in hallucinated prefixes.
# Country/city names (e.g. Itoophiyaa, Finfinnee) are intentionally excluded.
_PERSON_PRIOR_STEMS = (
    "abiy",
    "ahimad",
    "ahmad",
)


def extract_entities(summary: str) -> list[str]:
    """Runs of capitalised tokens; a sentence-initial token counts only when the next token is capitalised."""
    entities: list[str] = []
    for sent in _SENT_SPLIT.split(summary or ""):
        toks = [t.strip(_STRIP) for t in sent.split()]
        caps = [bool(t) and t[0].isupper() and any(c.isalpha() for c in t) and len(t) > 2 for t in toks]
        i = 0
        while i < len(toks):
            if not caps[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(toks) and caps[j + 1]:
                j += 1
            if i == 0 and j == 0:
                i += 1
                continue
            entities.append(" ".join(toks[i : j + 1]))
            i = j + 1
    return entities


# Canonical short-stem / Qubee spelling-variant equivalences for grounding metrics.
# Ensures e.g. 4-char "mana" matches nominative "manni", and "Itiyoophiyaa" matches "Itoophiyaa".
_CANONICAL_EQUIV_GROUPS: tuple[tuple[str, ...], ...] = (
    ("mana", "manni", "manne"),
    ("itoop", "itiyo"),
    ("pirez", "piree", "preez"),
    ("muumm", "mumme"),
    ("hogga", "hoogg"),
    ("abiy", "abiyy"),
    ("ahima", "ahmad", "ahmed"),
    ("doona", "donal"),
    ("tiraa", "trump"),
)
_EQUIV_LOOKUP: dict[str, tuple[str, ...]] = {
    stem: group for group in _CANONICAL_EQUIV_GROUPS for stem in group
}


def _subtoken_in_source(
    subtok: str,
    src_tokens: set[str],
    src_prefixes: set[str],
    canonical_equiv: bool = False,
) -> bool:
    if len(subtok) < PREFIX_LEN:
        if subtok in src_tokens:
            return True
        key = subtok
    else:
        key = subtok[:PREFIX_LEN]
        if key in src_prefixes:
            return True
    if not canonical_equiv:
        return False
    group = _EQUIV_LOOKUP.get(key)
    if not group:
        return False
    return any((alt in src_tokens) if len(alt) < PREFIX_LEN else (alt in src_prefixes) for alt in group)


def _token_in_source(
    tok: str,
    src_tokens: set[str],
    src_prefixes: set[str],
    canonical_equiv: bool = False,
) -> bool:
    parts = normalize_qubee_asr(tok).split()
    if not parts:
        return True
    return all(_subtoken_in_source(p, src_tokens, src_prefixes, canonical_equiv=canonical_equiv) for p in parts)


def unsupported_entities(
    source: str,
    summary: str,
    canonical_equiv: bool = False,
) -> tuple[list[str], list[str]]:
    """Return ``(all_entities, unsupported)``. An entity is supported if any of its tokens matches the source."""
    src_tokens = set(normalize_qubee_asr(source).split())
    src_prefixes = {t[:PREFIX_LEN] for t in src_tokens if len(t) >= PREFIX_LEN}
    ents = extract_entities(summary)
    bad = [
        e
        for e in ents
        if not any(_token_in_source(t, src_tokens, src_prefixes, canonical_equiv=canonical_equiv) for t in e.split())
    ]
    return ents, bad


def ungrounded_capitalized_tokens(
    source: str,
    summary: str,
    canonical_equiv: bool = False,
) -> list[str]:
    """Return individual capitalised tokens in ``summary`` that have no 5-letter prefix match
    in the lowercased ``source``.

    Checks:
    1. All tokens inside ``extract_entities(summary)`` (non-sentence-initial or multi-cap spans),
       catching partially-grounded spans such as ``"Pirezidaantiin Finfinnee Itoophiyaa"``.
    2. Sentence-initial singleton capitalised tokens only when they match a known Oromo
       institutional role/title prefix (``_INSTITUTIONAL_TITLE_PREFIXES``), avoiding false
       positives on ordinary sentence-initial words.
    """
    src_tokens = set(normalize_qubee_asr(source).split())
    src_prefixes = {t[:PREFIX_LEN] for t in src_tokens if len(t) >= PREFIX_LEN}
    bad: list[str] = []
    seen: set[str] = set()

    for ent in extract_entities(summary):
        for tok in ent.split():
            if tok not in seen and not _token_in_source(tok, src_tokens, src_prefixes, canonical_equiv=canonical_equiv):
                seen.add(tok)
                bad.append(tok)

    for sent in _SENT_SPLIT.split(summary or ""):
        toks = [t.strip(_STRIP) for t in sent.split() if t.strip(_STRIP)]
        if not toks:
            continue
        tok0 = toks[0]
        if not (tok0[0].isupper() and any(c.isalpha() for c in tok0) and len(tok0) > 2):
            continue
        norm0 = normalize_qubee_asr(tok0)
        if any(norm0.startswith(p) for p in _INSTITUTIONAL_TITLE_PREFIXES):
            if tok0 not in seen and not _token_in_source(tok0, src_tokens, src_prefixes, canonical_equiv=canonical_equiv):
                seen.add(tok0)
                bad.append(tok0)

    return bad


def ungrounded_person_title_priors(
    source: str,
    summary: str,
    canonical_equiv: bool = False,
) -> list[str]:
    """Return ungrounded person-name or institutional-title prior tokens in ``summary``.

    Targets recurring XL-Sum person/title hallucinations (e.g. ``Abiy``, ``Ahimad``,
    ``Ministirri``, ``Pirezidaantiin``) while intentionally excluding geographic names
    such as ``Itoophiyaa`` or ``Finfinnee``.
    """
    src_tokens = set(normalize_qubee_asr(source).split())
    src_prefixes = {t[:PREFIX_LEN] for t in src_tokens if len(t) >= PREFIX_LEN}
    hits: list[str] = []
    seen: set[str] = set()
    for raw in (summary or "").split():
        tok = raw.strip(_STRIP)
        if not tok or not tok[0].isupper() or len(tok) <= 2:
            continue
        norm = normalize_qubee_asr(tok)
        is_title = any(norm.startswith(p) for p in _INSTITUTIONAL_TITLE_PREFIXES)
        is_person = any(norm.startswith(p) for p in _PERSON_PRIOR_STEMS)
        if (
            (is_title or is_person)
            and tok not in seen
            and not _token_in_source(tok, src_tokens, src_prefixes, canonical_equiv=canonical_equiv)
        ):
            seen.add(tok)
            hits.append(tok)
    return hits


def person_title_hallucination_rate(
    sources: Sequence[str],
    summaries: Sequence[str],
    canonical_equiv: bool = False,
) -> dict:
    """Corpus-level diagnostics for ungrounded person/title priors and ungrounded capitalised tokens."""
    prior_hits = prior_docs = cap_hits = cap_docs = 0
    for src, summ in zip(sources, summaries):
        p = ungrounded_person_title_priors(src, summ, canonical_equiv=canonical_equiv)
        c = ungrounded_capitalized_tokens(src, summ, canonical_equiv=canonical_equiv)
        prior_hits += len(p)
        prior_docs += bool(p)
        cap_hits += len(c)
        cap_docs += bool(c)
    n = max(1, len(summaries))
    return {
        "person_title_prior_hits": prior_hits,
        "pct_summaries_with_person_title_prior": round(100 * prior_docs / n, 2),
        "ungrounded_cap_tokens_total": cap_hits,
        "pct_summaries_with_ungrounded_cap_token": round(100 * cap_docs / n, 2),
    }


def entity_precision_source(
    sources: Sequence[str],
    summaries: Sequence[str],
    canonical_equiv: bool = False,
) -> dict:
    """Corpus-level precision-source plus the share of summaries with >=1 unsupported entity."""
    total = unsupported = with_bad = with_any = 0
    for src, summ in zip(sources, summaries):
        ents, bad = unsupported_entities(src, summ, canonical_equiv=canonical_equiv)
        total += len(ents)
        unsupported += len(bad)
        with_any += bool(ents)
        with_bad += bool(bad)
    n = max(1, len(summaries))
    return {
        "entity_precision_source_pct": round(100 * (total - unsupported) / total, 2) if total else None,
        "entities_total": total,
        "entities_unsupported": unsupported,
        "pct_summaries_with_entities": round(100 * with_any / n, 2),
        "pct_summaries_with_unsupported_entity": round(100 * with_bad / n, 2),
    }


def repeat_3gram_pct(summaries: Sequence[str]) -> float:
    hits = 0
    for s in summaries:
        toks = s.lower().split()
        tri = [tuple(toks[j : j + 3]) for j in range(max(0, len(toks) - 2))]
        hits += len(tri) != len(set(tri))
    return round(100 * hits / max(1, len(summaries)), 2)


def lead_copy_pct(sources: Sequence[str], summaries: Sequence[str], lead_chars: int = 300, threshold: float = 0.8) -> float:
    """Share of summaries whose words come >``threshold`` from the first ``lead_chars`` of the source."""
    hits = 0
    for src, summ in zip(sources, summaries):
        lead = set(normalize_qubee_asr(src[:lead_chars]).split())
        words = set(normalize_qubee_asr(summ).split())
        hits += bool(words) and len(words & lead) / len(words) > threshold
    return round(100 * hits / max(1, len(summaries)), 2)


def bullet_repeat_3gram_pct(bullets_per_doc: Sequence[Sequence[str]]) -> float:
    """Share of bullets that repeat a word trigram inside themselves.

    A name recurring across bullets is normal, so repetition is counted per bullet.
    """
    return repeat_3gram_pct([b for bullets in bullets_per_doc for b in bullets])


def bullet_lead_copy_pct(
    windows_per_doc: Sequence[Sequence[str]],
    bullets_per_doc: Sequence[Sequence[str]],
    lead_chars: int = 300,
    threshold: float = 0.8,
) -> float:
    """Share of bullets whose words come >``threshold`` from the opening of any window of their document.

    De-duplication can drop bullets, so bullets are not paired with windows by position.
    """
    hits = total = 0
    for windows, bullets in zip(windows_per_doc, bullets_per_doc):
        leads = [set(normalize_qubee_asr(w[:lead_chars]).split()) for w in windows]
        for b in bullets:
            words = set(normalize_qubee_asr(b).split())
            total += 1
            hits += bool(words) and any(len(words & lead) / len(words) > threshold for lead in leads)
    return round(100 * hits / max(1, total), 2)


def audit_sample(
    ids: Sequence[str],
    sources: Sequence[str],
    summaries: Sequence[str],
    n: int = 50,
    seed: int = 13,
) -> list[dict]:
    """Rows for a human faithfulness audit: half flagged by the metric, half not, in random order."""
    flagged, clean = [], []
    for i, (src, summ) in enumerate(zip(sources, summaries)):
        ents, bad = unsupported_entities(src, summ)
        (flagged if bad else clean).append((i, ents, bad))
    rng = random.Random(seed)
    k = n // 2
    picked = rng.sample(flagged, min(k, len(flagged)))
    picked += rng.sample(clean, min(n - len(picked), len(clean)))
    rng.shuffle(picked)
    return [
        {
            "id": ids[i],
            "summary": summaries[i],
            "metric_entities": "; ".join(ents),
            "metric_unsupported": "; ".join(bad),
            "source": sources[i],
            "human_label": "",
            "human_notes": "",
        }
        for i, ents, bad in picked
    ]
