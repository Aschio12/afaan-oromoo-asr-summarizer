"""Unit and integration tests for entity grounding, beam reranking, and windowing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.pipeline import (
    WHISPER_GEN_KWARGS,
    OromoBroadcastPipeline,
    SourceGatedEntityLogitsProcessor,
    select_faithful_candidate,
    split_into_windows,
    summarize_bullets,
    summarize_texts,
)
from src.summary_metrics import (
    person_title_hallucination_rate,
    ungrounded_capitalized_tokens,
    ungrounded_person_title_priors,
    unsupported_entities,
)

LIVE_TRANSCRIPT = (
    "finfinnee keessatti duroonii qabaattee ammaa folkeewaa dhuqqa jelfama haara baay'ee "
    "duroonii obalaaliiftee mootummaan kuffisee bakka ati jirtu qoratee too'atamuu danda'e "
    "tajaajilii odeeffannoo nageen biyyaalessaa ibsi kalee baasanii yeroo murtoofneefii "
    "duroonifi waantota akka duroonii balaalisuun dhorka ta'uu labsi hayyamni duroonii "
    "balaalisuu kamuu yeroo ofii hin kennamuu jedhibsi baayi kunin sababa dhorka kanaan "
    "maalaa ta'ee addin baas rimsijii ammoo ibsi kuni kabaa'ee lolli humnootti sippileefii "
    "fi mootummaa federaalaa gidduutti deebi'ee erga eegalee torbaan tokkoon ta'uuf kan"
)

MBART_FAILURE_SUMMARY = (
    "Pirezidaantiin Finfinnee Itoophiyaa (PhD) tajaajilii odeeffannoo nageen "
    "biyyaalessaa ibsi kalee baasanii yeroo murtoofneefii duroonifi waantota."
)

AFRITEVA_FAILURE_SUMMARY = (
    "Ministirri odeeffannoo Nageen Biyyaalessaa Itoophiyaa ibsa kalee baasanii "
    "yeroo murtoofneefi waantota duroonii balaalisuun dhorka ta'uu beeksise."
)


class _DummyBatch(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device):
        return self


class _DummyTokenizer:
    def __init__(self):
        self.lang_code_to_id = {"sw_KE": 250044}

    def __call__(self, texts, add_special_tokens=True, **kwargs):
        if isinstance(texts, str):
            return {"input_ids": texts.split()}
        return _DummyBatch({"input_ids": torch.ones((len(texts), 8), dtype=torch.long)})

    def batch_decode(self, gen_ids, skip_special_tokens=True):
        return list(gen_ids)


class _DummySeq2SeqModel:
    def __init__(self, beam_outputs: list[str]):
        self.beam_outputs = beam_outputs
        self.last_gen_kwargs: dict = {}
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._param])

    def generate(self, **kwargs):
        self.last_gen_kwargs = {k: v for k, v in kwargs.items() if k != "input_features"}
        n_ret = int(kwargs.get("num_return_sequences", 1))
        batch_n = kwargs["input_ids"].shape[0]
        cands = self.beam_outputs[:n_ret]
        return cands * batch_n


class _DummyWhisperProcessor:
    class _Feat:
        def __call__(self, batch, sampling_rate=16000, return_tensors="pt"):
            return _DummyBatch({"input_features": torch.zeros((len(batch), 80, 10))})

    class _Tok:
        def batch_decode(self, gen_ids, skip_special_tokens=True):
            return [LIVE_TRANSCRIPT] * len(gen_ids)

    def __init__(self):
        self.feature_extractor = self._Feat()
        self.tokenizer = self._Tok()


class _DummyWhisperModel:
    def __init__(self):
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._param])

    def generate(self, **kwargs):
        return ["dummy"] * kwargs["input_features"].shape[0]


class TestEntityGrounding(unittest.TestCase):
    def test_existing_failure_examples_regression(self):
        # Baseline span-level check misses partially grounded entities in both examples
        self.assertEqual(unsupported_entities(LIVE_TRANSCRIPT, MBART_FAILURE_SUMMARY)[1], [])
        self.assertEqual(unsupported_entities(LIVE_TRANSCRIPT, AFRITEVA_FAILURE_SUMMARY)[1], [])

        # Token-level check catches the hallucinated tokens despite lowercased ASR source,
        # including sentence-initial institutional role/title "Ministirri".
        self.assertEqual(
            ungrounded_capitalized_tokens(LIVE_TRANSCRIPT, MBART_FAILURE_SUMMARY),
            ["Pirezidaantiin", "Itoophiyaa", "PhD"],
        )
        self.assertEqual(
            ungrounded_capitalized_tokens(LIVE_TRANSCRIPT, AFRITEVA_FAILURE_SUMMARY),
            ["Itoophiyaa", "Ministirri"],
        )

    def test_unsupported_oromo_institutional_titles_and_ordinary_sentence_starts(self):
        source = "tajaajilii odeeffannoo nageen biyyaalessaa ibsa kalee baase"
        # Unsupported sentence-initial institutional titles are caught
        self.assertEqual(ungrounded_capitalized_tokens(source, "Kantiibaan magaalaa ibsa baase."), ["Kantiibaan"])
        self.assertEqual(ungrounded_capitalized_tokens(source, "Komishinarri poolisii ibsa baase."), ["Komishinarri"])
        self.assertEqual(ungrounded_capitalized_tokens(source, "Bulchaan naannoo ibsa baase."), ["Bulchaan"])
        # Supported institutional title is NOT flagged
        self.assertEqual(
            ungrounded_capitalized_tokens("ministirri barnootaa ibsa baase", "Ministirri barnootaa ibsa baase."),
            [],
        )
        # Ordinary sentence-initial words are NOT flagged as hallucinated entities
        self.assertEqual(
            ungrounded_capitalized_tokens(source, "Ibsi kalee bahe dhorka ta'uu beeksise."),
            [],
        )
        self.assertEqual(
            ungrounded_capitalized_tokens(source, "Tajaajilii odeeffannoo ibsa baase."),
            [],
        )

    def test_hudhaa_and_prefix_normalization_consistency(self):
        source = "tajaajilii finfinnee keessatti ta’uu dandaʼa"
        # Different hudhaa characters and case suffixes share >=5-char prefix
        summary = "Tajaajilii Finfinnee’tti Taʼuu Danda'an."
        self.assertEqual(ungrounded_capitalized_tokens(source, summary), [])

    def test_short_tokens_require_exact_match_and_hyphen_splitting(self):
        source = "ibsi bbc oromoo bahe"
        self.assertEqual(ungrounded_capitalized_tokens(source, "Ibsi BBC Oromoo bahe."), [])
        self.assertEqual(ungrounded_capitalized_tokens(source, "Ibsi BBC-Itoophiyaa bahe."), ["BBC-Itoophiyaa"])

    def test_person_title_priors_exclude_geographic_names_and_grounded_mentions(self):
        # Itoophiyaa / Finfinnee are never flagged as person/title priors, even if absent from source
        self.assertEqual(
            ungrounded_person_title_priors("ibsi kalee bahe", "Itoophiyaa fi Finfinnee keessatti ibsi bahe."),
            [],
        )
        # Abiy Ahimad / Ministirri Muummee are flagged when absent from source
        self.assertEqual(
            ungrounded_person_title_priors(
                LIVE_TRANSCRIPT,
                "Ministirri Muummee Abiy Ahimad to'annoon seeraa ibsi.",
            ),
            ["Ministirri", "Muummee", "Abiy", "Ahimad"],
        )
        # Grounded mentions in source are NOT flagged
        self.assertEqual(
            ungrounded_person_title_priors(
                "ministirri muummee abiy ahimad finfinnee keessatti dubbatan",
                "Ministirri Muummee Abiy Ahimad Finfinnee keessatti dubbatan.",
            ),
            [],
        )
        diag = person_title_hallucination_rate(
            [LIVE_TRANSCRIPT, LIVE_TRANSCRIPT],
            ["Ministirri Muummee Abiy Ahimad ibsi.", "Tajaajilii odeeffannoo ibsi."],
        )
        self.assertEqual(diag["person_title_prior_hits"], 4)
        self.assertEqual(diag["pct_summaries_with_person_title_prior"], 50.0)

    def test_metric_canonical_mana_and_spelling_variants(self):
        # Default canonical_equiv=False leaves reranking behavior unchanged;
        # canonical_equiv=True corrects evaluation-only false positives.
        self.assertEqual(
            ungrounded_capitalized_tokens(
                "dhimmicha mana murtii olaanaatti geessan",
                "Manni Murtii Olaanaa Ameerikaa murtee kenne.",
                canonical_equiv=False,
            ),
            ["Manni", "Ameerikaa"],
        )
        self.assertEqual(
            ungrounded_capitalized_tokens(
                "dhimmicha mana murtii olaanaatti geessan",
                "Manni Murtii Olaanaa Ameerikaa murtee kenne.",
                canonical_equiv=True,
            ),
            ["Ameerikaa"],
        )
        self.assertEqual(
            ungrounded_capitalized_tokens(
                "preezidaantiin naannoo itiyoophiyaa ibsa kennan",
                "Pirezidaantiin Naannoo Itoophiyaa ibsa kennan.",
                canonical_equiv=True,
            ),
            [],
        )
        self.assertEqual(
            ungrounded_person_title_priors(
                "preezidaantiin naannoo somaalee ibsa kennan",
                "Pirezidaantiin Naannoo Somaalee ibsa kennan.",
                canonical_equiv=True,
            ),
            [],
        )


class TestBeamReranking(unittest.TestCase):
    def test_rerank_disabled_by_default(self):
        tok = _DummyTokenizer()
        cands = [
            MBART_FAILURE_SUMMARY,
            "Dhorka.",
            "Tajaajilii odeeffannoo nageen biyyaalessaa ibsi kalee baasanii dhorka ta'uu beeksise.",
        ]
        model = _DummySeq2SeqModel(cands)
        out = summarize_texts([LIVE_TRANSCRIPT], tok, model)
        self.assertNotIn("num_return_sequences", model.last_gen_kwargs)
        self.assertEqual(out[0], MBART_FAILURE_SUMMARY)

    def test_rerank_enabled_rejects_short_omission_stub(self):
        cands = [
            MBART_FAILURE_SUMMARY,
            "Dhorka.",
            "Ibsa.",
            "Tajaajilii odeeffannoo nageen biyyaalessaa ibsi kalee baasanii dhorka ta'uu beeksise.",
        ]
        chosen = select_faithful_candidate(LIVE_TRANSCRIPT, cands)
        self.assertEqual(
            chosen,
            "Tajaajilii odeeffannoo nageen biyyaalessaa ibsi kalee baasanii dhorka ta'uu beeksise.",
        )

    def test_rerank_tie_breaker_prefers_higher_source_overlap(self):
        cands = [
            "Ibsi kalee baasanii dhorka ta'uu.",
            "Tajaajilii odeeffannoo nageen biyyaalessaa ibsi kalee baasanii yeroo murtoofneefii dhorka ta'uu beeksise.",
        ]
        chosen = select_faithful_candidate(LIVE_TRANSCRIPT, cands)
        self.assertEqual(chosen, cands[1])

    def test_rerank_does_not_reject_valid_short_summary_on_long_source(self):
        long_source = " ".join([LIVE_TRANSCRIPT] * 6)  # ~444 words
        valid_short = "Tajaajilii odeeffannoo nageen biyyaalessaa ibsa baase."  # 7 words
        cands = [
            "Pirezidaantiin Finfinnee Itoophiyaa (PhD) ibsa kalee baasee dhorka ta'uu labsi.",  # 11 words, hallucinated
            valid_short,
        ]
        chosen = select_faithful_candidate(long_source, cands)
        self.assertEqual(chosen, valid_short)

    def test_rerank_penalizes_heavy_verbatim_source_copy(self):
        # Candidate 0 copies 100% of its words verbatim from the source opening;
        # Candidate 1 is abstractive (uses "beeksise" / "dhaabbanni") and grounded.
        verbatim_copy = "finfinnee keessatti duroonii qabaattee ammaa folkeewaa dhuqqa jelfama haara baay'ee"
        abstractive = "Tajaajilii odeeffannoo nageen biyyaalessaa ibsa baaseen duroonii dhorkamuu beeksise."
        chosen = select_faithful_candidate(LIVE_TRANSCRIPT, [verbatim_copy, abstractive])
        self.assertEqual(chosen, abstractive)

    def test_entity_guard_and_diverse_beams_opt_in_and_fallback(self):
        tok = _DummyTokenizer()
        cands = [
            "Ministirri Muummee Abiy Ahimad ibsa baase.",
            "Tajaajilii odeeffannoo nageen biyyaalessaa ibsa baase.",
        ]
        model = _DummySeq2SeqModel(cands)
        # Defaults: all experimental flags off
        out_default = summarize_texts([LIVE_TRANSCRIPT], tok, model)
        self.assertNotIn("num_beam_groups", model.last_gen_kwargs)
        self.assertNotIn("num_return_sequences", model.last_gen_kwargs)
        self.assertEqual(out_default[0], cands[0])

        # Diverse beams + entity_guard enabled
        out_guarded = summarize_texts(
            [LIVE_TRANSCRIPT],
            tok,
            model,
            entity_guard=True,
            diverse_beams=True,
            diversity_penalty=0.5,
        )
        self.assertEqual(model.last_gen_kwargs.get("num_beam_groups"), 4)
        self.assertEqual(model.last_gen_kwargs.get("diversity_penalty"), 0.5)
        self.assertEqual(out_guarded[0], cands[1])

        # Fallback when installed transformers/model rejects num_beam_groups
        class _StrictGenerateModel(_DummySeq2SeqModel):
            def generate(self, **kwargs):
                if "num_beam_groups" in kwargs:
                    raise ValueError("num_beam_groups unsupported")
                return super().generate(**kwargs)

        strict_model = _StrictGenerateModel(cands)
        with self.assertWarns(RuntimeWarning):
            out_fb = summarize_texts([LIVE_TRANSCRIPT], tok, strict_model, entity_guard=True, diverse_beams=True)
        self.assertNotIn("num_beam_groups", strict_model.last_gen_kwargs)
        self.assertEqual(out_fb[0], cands[1])

        # strict_diverse=True forbids silent fallback
        with self.assertRaises(RuntimeError):
            summarize_texts([LIVE_TRANSCRIPT], tok, strict_model, entity_guard=True, diverse_beams=True, strict_diverse=True)

        # trust_diverse_remote_code=True loads pinned custom_generate revision
        class _RemoteDiverseModel(_DummySeq2SeqModel):
            def __init__(self, cands):
                super().__init__(cands)
                self.loaded_args = None

            def load_custom_generate(self, repo, trust_remote_code=False, revision=None):
                self.loaded_args = (repo, trust_remote_code, revision)
                return lambda **kw: "custom_fn"

        remote_model = _RemoteDiverseModel(cands)
        out_remote = summarize_texts(
            [LIVE_TRANSCRIPT],
            tok,
            remote_model,
            entity_guard=True,
            diverse_beams=True,
            trust_diverse_remote_code=True,
            strict_diverse=True,
        )
        self.assertIsNotNone(remote_model.loaded_args)
        self.assertEqual(remote_model.loaded_args[1], True)
        self.assertEqual(len(remote_model.loaded_args[2]), 40)
        self.assertTrue(callable(remote_model.last_gen_kwargs.get("custom_generate")))
        self.assertEqual(out_remote[0], cands[1])


class TestWindowingAndPipelineIntegration(unittest.TestCase):
    def test_windowing_is_independent_of_whisper_decoding(self):
        whisper_before = dict(WHISPER_GEN_KWARGS)
        count = lambda t: len(t.split())
        windows_400 = split_into_windows([LIVE_TRANSCRIPT], count, max_tokens=400, min_tokens=10)
        windows_40 = split_into_windows([LIVE_TRANSCRIPT], count, max_tokens=40, min_tokens=10)
        self.assertEqual(len(windows_400), 1)
        self.assertGreater(len(windows_40), 1)
        self.assertEqual(WHISPER_GEN_KWARGS, whisper_before)

    def test_controlled_two_topic_short_vs_long_broadcast_windowing(self):
        # 1. Short 74-token two-topic clip stays in 1 window even at the minimum 120-token slider:
        #    a 1-sentence summarizer therefore sees both topics in one window.
        count = lambda t: len(t.split())
        self.assertEqual(len(split_into_windows([LIVE_TRANSCRIPT], count, max_tokens=120, min_tokens=60)), 1)

        # 2. Longer multi-segment broadcast (~280 words across 2 distinct topics):
        topic_a_seg = " ".join(["finfinnee keessatti tajaajilii odeeffannoo duroonii dhorke"] * 20)  # 140 words
        topic_b_seg = " ".join(["mootummaan federaalaa fi loltoonni waliigaltee nageenyaa mallatteessan"] * 20)  # 140 words

        class _TopicAwareModel:
            def __init__(self):
                self._p = torch.nn.Parameter(torch.zeros(1))

            def parameters(self):
                return iter([self._p])

            def generate(self, **kwargs):
                # Simulates a 1-sentence XL-Sum summarizer that captures the opening topic of each window
                n = kwargs["input_ids"].shape[0]
                if n == 1:
                    return ["Tajaajilii odeeffannoo Finfinnee keessatti duroonii dhorke."]
                return [
                    "Tajaajilii odeeffannoo Finfinnee keessatti duroonii dhorke.",
                    "Mootummaan federaalaa waliigaltee nageenyaa mallatteesse.",
                ]

        tok = _DummyTokenizer()
        model = _TopicAwareModel()
        bullets_400, win_400 = summarize_bullets([topic_a_seg, topic_b_seg], tok, model, max_tokens=400)
        bullets_160, win_160 = summarize_bullets([topic_a_seg, topic_b_seg], tok, model, max_tokens=160)

        self.assertEqual(len(win_400), 1)
        self.assertEqual(len(bullets_400), 1)
        self.assertEqual(len(win_160), 2)
        self.assertEqual(len(bullets_160), 2)
        self.assertIn("duroonii", bullets_160[0].lower())
        self.assertIn("nageenyaa", bullets_160[1].lower())

    def test_pipeline_integration_baseline_vs_modified(self):
        cands = [
            MBART_FAILURE_SUMMARY,
            "Dhorka.",
            "Tajaajilii odeeffannoo nageen biyyaalessaa ibsi kalee baasanii yeroo murtoofneefii dhorka ta'uu beeksise.",
            "Lolli mootummaa federaalaa gidduutti deebi'ee eegale.",
        ]
        tok = _DummyTokenizer()
        seq_model = _DummySeq2SeqModel(cands)
        w_proc, w_model = _DummyWhisperProcessor(), _DummyWhisperModel()

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            import soundfile as sf

            sf.write(tmp.name, torch.zeros(16000).numpy(), 16000)
            with (
                patch("src.pipeline.load_whisper", return_value=(w_proc, w_model)),
                patch("src.pipeline.load_summarizer", return_value=(tok, seq_model)),
            ):
                pipe = OromoBroadcastPipeline("w_dir", summarizer_adapter="m_dir", device="cpu")
                baseline = pipe.run(tmp.name)
                modified = pipe.run(tmp.name, window_tokens=40, faithfulness_rerank=True)

        # Baseline: rerank off, 1 window, catches ungrounded tokens in flagged_entities
        self.assertEqual(len(baseline.windows), 1)
        self.assertEqual(baseline.bullets[0], MBART_FAILURE_SUMMARY)
        self.assertEqual(baseline.flagged_entities[0], ["Pirezidaantiin", "Itoophiyaa", "PhD"])

        # Modified: rerank on + smaller windowing -> multiple windows, faithful bullet selected
        self.assertGreater(len(modified.windows), 1)
        self.assertEqual(modified.flagged_entities[0], [])
        self.assertIn("Tajaajilii odeeffannoo", modified.bullets[0])


class _SubwordTokenizer(_DummyTokenizer):
    """Deterministic subword tokenizer with shared prefixes for logits-processor tests."""

    # Token IDs:
    # 10="Mini", 11="stir", 12="ri", 13="ra", 14="steera"
    # 20="Ab", 21="iy", 22="yi", 23="dallaa", 24="Ahm", 25="ed"
    # 30="Pi", 31="rez", 32="idaant", 33="iin", 34="reez", 35="ii"
    # 40="Muum", 41="mee"
    # 50="Doo", 51="naald", 52="Don", 53="ald"
    # 60="Ti", 61="raamp", 62="Tr", 63="ump", 64="ii"
    _VOCAB = {
        10: "Mini",
        11: "stir",
        12: "ri",
        13: "ra",
        14: "steera",
        20: "Ab",
        21: "iy",
        22: "yi",
        23: "dallaa",
        24: "Ahm",
        25: "ed",
        30: "Pi",
        31: "rez",
        32: "idaant",
        33: "iin",
        34: "reez",
        35: "ii",
        40: "Muum",
        41: "mee",
        50: "Doo",
        51: "naald",
        52: "Don",
        53: "ald",
        60: "Ti",
        61: "raamp",
        62: "Tr",
        63: "ump",
        64: "ii",
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        s = text.strip()
        if s == "Ministirri":
            return [10, 11, 12]
        if s == "Ministira":
            return [10, 11, 13]
        if s == "Ministeera":
            return [10, 14]
        if s == "Abiy":
            return [20, 21]
        if s in ("Abiyyi", "Abiyyin", "Abiyyiin"):
            return [20, 21, 22]
        if s == "Ahmed":
            return [24, 25]
        if s == "Abdallaa":
            return [20, 23]
        if s in ("Pirezidaantiin", "Pirezidantiin"):
            return [30, 31, 32, 33]
        if s in ("Pireezidaantiin", "Pireezidantiin"):
            return [30, 34, 32, 33]
        if s in ("Pirezidaantii", "Pirezidantii"):
            return [30, 31, 32, 35]
        if s in ("Muummee", "Muummeen"):
            return [40, 41]
        if s == "Doonaald":
            return [50, 51]
        if s == "Donald":
            return [52, 53]
        if s == "Tiraamp":
            return [60, 61]
        if s in ("Tiraampi", "Tiraampii"):
            return [60, 61, 64]
        if s == "Trump":
            return [62, 63]
        return [99]

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return "".join(self._VOCAB.get(int(t), "") for t in token_ids)


class SourceGatedEntitySuppressionTests(unittest.TestCase):
    def test_unsupported_prior_phrase_suppressed_at_completion(self):
        tok = _SubwordTokenizer()
        proc = SourceGatedEntityLogitsProcessor(
            ["Oduu haaraa Finfinnee irraa argame."],
            tok,
            num_beams=1,
            prior_families=((("minis",), ("Ministirri",)), (("abiy",), ("Abiy",))),
        )
        # Before generating "Mini" + "stir", neither "Mini" (10) nor "ri" (12) is blocked globally
        scores_root = torch.zeros((1, 50))
        out_root = proc(torch.tensor([[1]]), scores_root.clone())
        self.assertEqual(out_root[0, 10].item(), 0.0)
        self.assertEqual(out_root[0, 12].item(), 0.0)
        self.assertEqual(out_root[0, 20].item(), 0.0)

        # After [10, 11] ("Mini", "stir"), completing token 12 ("ri") IS suppressed
        scores_cont = torch.zeros((1, 50))
        out_cont = proc(torch.tensor([[1, 10, 11]]), scores_cont.clone())
        self.assertEqual(out_cont[0, 12].item(), float("-inf"))

    def test_source_supported_entities_remain_generatable(self):
        tok = _SubwordTokenizer()
        proc = SourceGatedEntityLogitsProcessor(
            ["Ministirri Fayyaa ibsa kenne."],
            tok,
            num_beams=1,
            prior_families=((("minis",), ("Ministirri",)), (("abiy",), ("Abiy",))),
        )
        # "Ministirri" is in source -> [10, 11, 12] must NOT be blocked
        out_minis = proc(torch.tensor([[1, 10, 11]]), torch.zeros((1, 50)))
        self.assertEqual(out_minis[0, 12].item(), 0.0)
        # "Abiy" is NOT in source -> after [20] ("Ab"), [21] ("iy") IS blocked
        out_abiy = proc(torch.tensor([[1, 20]]), torch.zeros((1, 50)))
        self.assertEqual(out_abiy[0, 21].item(), float("-inf"))

    def test_shared_subword_tokens_not_globally_blocked(self):
        tok = _SubwordTokenizer()
        proc = SourceGatedEntityLogitsProcessor(
            ["Obbo Abdallaa Ushee ibsa kennan."],
            tok,
            num_beams=1,
            prior_families=((("abiy",), ("Abiy",)),),
        )
        # Shared prefix "Ab" (20) is allowed, and "Abdallaa" continuation (23) is allowed,
        # while only "iy" (21) after "Ab" is suppressed.
        out_root = proc(torch.tensor([[1]]), torch.zeros((1, 50)))
        self.assertEqual(out_root[0, 20].item(), 0.0)
        out_cont = proc(torch.tensor([[1, 20]]), torch.zeros((1, 50)))
        self.assertEqual(out_cont[0, 21].item(), float("-inf"))
        self.assertEqual(out_cont[0, 23].item(), 0.0)

    def test_oromo_spelling_and_morphological_variants_preserved(self):
        tok = _SubwordTokenizer()
        # Source uses "Pireezidaantii" (double ee + -ii) and "Abiyyiin" (-yiin) and "MM"
        proc = SourceGatedEntityLogitsProcessor(
            ["Pireezidaantii biyyattii fi MM Abiyyiin waliin mari'atan."],
            tok,
            num_beams=1,
        )
        # Variant "Pirezidaantiin" (single e + -iin) should remain unblocked
        out_pirez = proc(torch.tensor([[1, 30, 31, 32]]), torch.zeros((1, 50)))
        self.assertEqual(out_pirez[0, 33].item(), 0.0)
        # Variant "Abiy" should remain unblocked
        out_abiy = proc(torch.tensor([[1, 20]]), torch.zeros((1, 50)))
        self.assertEqual(out_abiy[0, 21].item(), 0.0)
        # "MM" in source preserves "Ministirri Muummee" expansion
        out_minis = proc(torch.tensor([[1, 10, 11]]), torch.zeros((1, 50)))
        self.assertEqual(out_minis[0, 12].item(), 0.0)

    def test_batched_inputs_and_beam_expansion(self):
        tok = _SubwordTokenizer()
        # Sample 0 supports "Abiy"; Sample 1 does NOT support "Abiy"
        proc = SourceGatedEntityLogitsProcessor(
            ["Obbo Abiy marii gaggeessan.", "Oduu naannoo Naqamtee irraa."],
            tok,
            num_beams=4,
            prior_families=((("abiy",), ("Abiy",)),),
        )
        # 2 samples * 4 beams = 8 rows, all ending with prefix [20] ("Ab")
        input_ids = torch.tensor([[1, 20]] * 8)
        scores = torch.zeros((8, 50))
        out = proc(input_ids, scores)
        for row in range(4):
            self.assertEqual(out[row, 21].item(), 0.0)
        for row in range(4, 8):
            self.assertEqual(out[row, 21].item(), float("-inf"))

    def test_generic_mm_does_not_unlock_titles_while_contextual_mm_abiy_does(self):
        tok = _SubwordTokenizer()
        # "10 mm" measurement must NOT unlock Ministirri / Muummee
        proc_generic = SourceGatedEntityLogitsProcessor(
            ["Bishaan 10 mm roobeera."],
            tok,
            num_beams=1,
        )
        out_minis_gen = proc_generic(torch.tensor([[1, 10, 11]]), torch.zeros((1, 70)))
        out_muum_gen = proc_generic(torch.tensor([[1, 40]]), torch.zeros((1, 70)))
        self.assertEqual(out_minis_gen[0, 12].item(), float("-inf"))
        self.assertEqual(out_muum_gen[0, 41].item(), float("-inf"))

        # Contextual "MM Abiy" MUST unlock Ministirri / Muummee
        proc_ctx = SourceGatedEntityLogitsProcessor(
            ["MM Abiy ibsa kennan."],
            tok,
            num_beams=1,
        )
        out_minis_ctx = proc_ctx(torch.tensor([[1, 10, 11]]), torch.zeros((1, 70)))
        out_muum_ctx = proc_ctx(torch.tensor([[1, 40]]), torch.zeros((1, 70)))
        self.assertEqual(out_minis_ctx[0, 12].item(), 0.0)
        self.assertEqual(out_muum_ctx[0, 41].item(), 0.0)

    def test_donald_trump_spelling_variants_source_gated(self):
        tok = _SubwordTokenizer()
        # Unsupported -> both Doonaald/Donald and Tiraamp/Trump suppressed at completion
        proc_unsup = SourceGatedEntityLogitsProcessor(
            ["Oduu Finfinnee irraa."],
            tok,
            num_beams=1,
        )
        self.assertEqual(proc_unsup(torch.tensor([[1, 50]]), torch.zeros((1, 70)))[0, 51].item(), float("-inf"))
        self.assertEqual(proc_unsup(torch.tensor([[1, 52]]), torch.zeros((1, 70)))[0, 53].item(), float("-inf"))
        self.assertEqual(proc_unsup(torch.tensor([[1, 60]]), torch.zeros((1, 70)))[0, 61].item(), float("-inf"))
        self.assertEqual(proc_unsup(torch.tensor([[1, 62]]), torch.zeros((1, 70)))[0, 63].item(), float("-inf"))

        # Supported via English spelling "Donald Trump" -> Oromo "Doonaald Tiraamp" also allowed
        proc_sup = SourceGatedEntityLogitsProcessor(
            ["Pirezidaantiin Donald Trump dubbatan."],
            tok,
            num_beams=1,
        )
        self.assertEqual(proc_sup(torch.tensor([[1, 50]]), torch.zeros((1, 70)))[0, 51].item(), 0.0)
        self.assertEqual(proc_sup(torch.tensor([[1, 60]]), torch.zeros((1, 70)))[0, 61].item(), 0.0)

    def test_ahmed_spelling_variant_source_gated(self):
        tok = _SubwordTokenizer()
        proc_unsup = SourceGatedEntityLogitsProcessor(["Oduu Finfinnee irraa."], tok, num_beams=1)
        self.assertEqual(proc_unsup(torch.tensor([[1, 24]]), torch.zeros((1, 70)))[0, 25].item(), float("-inf"))
        proc_sup = SourceGatedEntityLogitsProcessor(["Obbo Ahmed ibsa kennan."], tok, num_beams=1)
        self.assertEqual(proc_sup(torch.tensor([[1, 24]]), torch.zeros((1, 70)))[0, 25].item(), 0.0)

    def test_summarize_texts_passes_logits_processor_when_enabled(self):
        tok = _SubwordTokenizer()
        model = _DummySeq2SeqModel(["Oduu haaraa Naqamtee irraa."])
        summarize_texts(
            ["Oduu haaraa Naqamtee irraa."],
            tok,
            model,
            faithfulness_rerank=True,
            entity_guard=True,
            source_entity_suppression=True,
        )
        self.assertIn("logits_processor", model.last_gen_kwargs)
        procs = model.last_gen_kwargs["logits_processor"]
        self.assertTrue(any(isinstance(p, SourceGatedEntityLogitsProcessor) for p in procs))


if __name__ == "__main__":
    unittest.main()
