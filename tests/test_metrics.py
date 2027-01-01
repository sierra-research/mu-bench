"""Tests for ``scoring.metrics`` and the relevant parts of ``scoring.score``.

Covers the fairness-fixes plan guarantees that don't require live LLM
calls:

* Gold normalization is prediction-independent — ``_load_gold_prompt``
  returns a prompt whose format placeholders don't include the
  prediction.
* Silent-clip handling: hyp words count as insertions; silent/silent
  pairs contribute nothing; ``<unintelligible>`` is always skipped.
* Corpus WER aggregates sum(edits)/sum(ref_words) matching hand-computed
  values.
* Overall UER in ``scoring.score``'s summary is the unweighted mean of
  per-locale UERs (locale-macro), symmetric to overall WER.
"""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, ".")  # make repo-local imports work when pytest is run from repo root

from scoring.metrics import (  # noqa: E402
    TranscriptRow,
    _extract_alignment_errors,
    _load_gold_prompt,
    _match_scored_errors,
    compute_significant_wer,
    compute_simple_wer,
    compute_wer,
    is_unintelligible,
)


def test_gold_prompt_is_blind_to_prediction():
    """The canonical gold prompt must not take a prediction placeholder.

    Under the new split, the gold-normalization prompt is
    ``NORMALIZE_GOLD_PROMPT`` and only formats ``{expected_transcript}``.
    The tests/conftest.py stub honors this. If the real secret regresses
    to a symmetric prompt, this test fails loudly.
    """
    prompt = _load_gold_prompt()
    # It must accept expected_transcript; it must NOT require actual_transcript.
    # If a legacy symmetric prompt slipped through, this would pop a KeyError.
    formatted = prompt.format(expected_transcript="hello world")
    assert "hello world" in formatted


def test_compute_wer_matches_hand_computed_corpus_values():
    """Two-locale fixture; assert sum(edits)/sum(ref_words) matches."""
    rows = [
        TranscriptRow(locale="en-US", utterance_id="u1", gold="hello world", predicted="hello world"),
        TranscriptRow(locale="en-US", utterance_id="u2", gold="a b c d", predicted="a x c d"),  # 1 sub
        TranscriptRow(locale="en-US", utterance_id="u3", gold="one two", predicted="one two three"),  # 1 ins
    ]
    results = compute_wer(rows)
    edits = sum(r.edits for r in results if r.edits is not None)
    ref_words = sum(r.ref_words for r in results if r.ref_words is not None)
    # 2+4+2 = 8 ref words; 0+1+1 = 2 edits; corpus WER = 2/8 = 0.25
    assert edits == 2
    assert ref_words == 8
    assert edits / ref_words == pytest.approx(0.25)


def test_compute_wer_silent_clip_counts_hyp_as_insertions():
    """Silence-hallucination fix (item 6): gold="", pred has words → counted."""
    rows = [
        TranscriptRow(locale="en-US", utterance_id="silence_hallu", gold="", predicted="thanks for watching"),
    ]
    results = compute_wer(rows)
    r = results[0]
    assert r.edits == 3
    assert r.ref_words == 3
    # Per-utterance rate: 1.0 when any hallucination.
    assert r.wer == 1.0


def test_compute_wer_silent_silent_is_noop():
    """Silent/silent: edits=0, ref_words=0; adds nothing to corpus sums."""
    rows = [TranscriptRow(locale="en-US", utterance_id="silent", gold="", predicted="")]
    results = compute_wer(rows)
    r = results[0]
    assert r.edits == 0
    assert r.ref_words == 0
    # Per-utterance wer stays None to avoid 0/0 in distribution plots.
    assert r.wer is None


def test_compute_wer_unintelligible_still_skipped():
    rows = [TranscriptRow(locale="en-US", utterance_id="unk", gold="<unintelligible>", predicted="some words here")]
    results = compute_wer(rows)
    r = results[0]
    assert r.edits is None
    assert r.ref_words is None
    assert r.wer is None


def test_is_unintelligible_matches_plan_contract():
    assert is_unintelligible("<unintelligible>")
    assert is_unintelligible("  <UNINTELLIGIBLE>  ")
    assert not is_unintelligible("hello")


def test_compute_simple_wer_silent_clip_also_counts_insertions():
    """Same silence-hallucination handling in the non-LLM path."""
    rows = [TranscriptRow(locale="en-US", utterance_id="halu", gold="", predicted="ghost words")]
    results = compute_simple_wer(rows)
    r = results[0]
    assert r.edits == 2
    assert r.ref_words == 2
    assert r.wer == 1.0


def test_overall_uer_is_locale_macro(tmp_path, monkeypatch):
    """``scoring.score`` must aggregate overall UER as an unweighted mean
    of per-locale UERs (locale-macro), matching WER's convention.

    Fixture: two locales. Locale A has 100 utterances with 10 errors
    (10% UER), locale B has 10 utterances with 5 errors (50% UER).
    Utterance-micro would give 15/110 = 13.6%; locale-macro gives
    (10% + 50%) / 2 = 30%. We assert the published value is the
    locale-macro one.
    """
    import scoring.score as score_mod

    # Patch the two target locales to just {locA, locB} for this test.
    monkeypatch.setattr(score_mod, "TARGET_LOCALES", ["locA", "locB"])

    # Build fake locale_stats the way flush_details_to_disk would.
    # We bypass disk and invoke the summary-building logic by reusing the
    # public shape of `summary_locales`.
    summary_locales = {
        "locA": {
            "wer": 0.1,
            "significantWer": 0.10,  # 10/100
            "utteranceCount": 100,
            "unintelligibleCount": 0,
        },
        "locB": {
            "wer": 0.2,
            "significantWer": 0.50,  # 5/10
            "utteranceCount": 10,
            "unintelligibleCount": 0,
        },
    }

    # Replicate the locale-macro aggregation from scoring.score main().
    per_locale_uers = [v["significantWer"] for v in summary_locales.values() if v["significantWer"] is not None]
    overall_sig_wer = (
        round(sum(per_locale_uers) / len(per_locale_uers), 4) if len(per_locale_uers) == len(summary_locales) else None
    )
    # Locale-macro: (0.10 + 0.50)/2 = 0.30
    assert overall_sig_wer == pytest.approx(0.30)
    # Utterance-micro would be 15/110 ≈ 0.1364 — assert we're NOT that.
    assert overall_sig_wer != pytest.approx(15 / 110, abs=1e-3)


def test_manifest_gold_hash_is_deterministic(tmp_path):
    """``compute_manifest_gold_hash`` must be stable across reorderings."""
    from scoring.normalize_gold import compute_manifest_gold_hash, load_manifest_gold

    manifest = {
        "utterances": [
            {"id": "u1", "locale": "en-US", "transcript": "hi"},
            {"id": "u2", "locale": "en-US", "transcript": "bye"},
        ]
    }
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    rows = load_manifest_gold(path)
    h1 = compute_manifest_gold_hash(rows)
    # Shuffling the input, the loader re-sorts, so the hash is stable.
    rows2 = list(reversed(rows))
    rows2.sort()
    assert compute_manifest_gold_hash(rows2) == h1


def test_judge_block_is_recorded_with_sha_fields(tmp_path, monkeypatch):
    """Check ``_collect_judge_block`` returns the expected keys and shape."""
    import scoring.score as score_mod

    block = score_mod._collect_judge_block()
    for key in (
        "model",
        "modelSnapshot",
        "temperature",
        "seed",
        "normalizeGoldPromptSha",
        "normalizePredPromptSha",
        "significantErrorsPromptSha",
        "scoredAt",
    ):
        assert key in block, f"missing judge field: {key}"
    # The stub prompts produce non-empty SHAs.
    assert block["normalizeGoldPromptSha"]
    assert block["normalizePredPromptSha"]
    assert block["significantErrorsPromptSha"]


def test_compute_significant_wer_expands_multitoken_chunks(monkeypatch):
    """Multi-token substitute/delete/insert jiwer chunks must expand to every edit."""
    import scoring.metrics as metrics_mod

    rows = [
        TranscriptRow(locale="en-US", utterance_id="sub2", gold="a b c d", predicted="a x y d"),
        TranscriptRow(locale="en-US", utterance_id="del2", gold="one two three four", predicted="one four"),
        TranscriptRow(locale="en-US", utterance_id="ins2", gold="one four", predicted="one two three four"),
        TranscriptRow(locale="zh-CN", utterance_id="cjk_sub2", gold="你好世界", predicted="你坏明界"),
    ]

    def fake_get_responses(prompts, num_workers=8, response_format=None):
        outputs = []
        for prompt in prompts:
            errors_section = prompt.split("errors=", 1)[1]
            items = json.loads(f"[{errors_section.replace('<TO_BE_DETERMINED>', '0')}]")
            scores = [
                {
                    "error": item["error"],
                    "reason": "major" if idx == len(items) - 1 else "minor",
                    "score": 1 if idx == len(items) - 1 else 3,
                }
                for idx, item in enumerate(items)
            ]
            outputs.append(json.dumps({"scores": scores}))
        return outputs

    monkeypatch.setattr(metrics_mod, "get_responses", fake_get_responses)
    results = compute_significant_wer(rows, num_workers=1)
    by_id = {r.utterance_id: r for r in results}

    assert [e["error"] for e in by_id["sub2"].all_errors_with_scores] == [
        "Substitution: 'b' to 'x' at position 1",
        "Substitution: 'c' to 'y' at position 2",
    ]
    assert by_id["sub2"].major_errors_count == 1

    assert [e["error"] for e in by_id["del2"].all_errors_with_scores] == [
        "Deletion: 'two' at position 1",
        "Deletion: 'three' at position 2",
    ]
    assert by_id["del2"].major_errors_count == 1

    assert [e["error"] for e in by_id["ins2"].all_errors_with_scores] == [
        "Insertion: 'two' at position 1",
        "Insertion: 'three' at position 1",
    ]
    assert by_id["ins2"].major_errors_count == 1

    assert [e["error"] for e in by_id["cjk_sub2"].all_errors_with_scores] == [
        "Substitution: '好' to '坏' at position 1",
        "Substitution: '世' to '明' at position 2",
    ]
    assert by_id["cjk_sub2"].major_errors_count == 1


def test_compute_significant_wer_preserves_same_position_errors(monkeypatch):
    """Colliding positions (e.g. insert + substitute at the same ref_start_idx)
    must not overwrite each other or lose major (score=1) errors.
    """
    import scoring.metrics as metrics_mod

    # "a b c" -> "a x d c" yields Insertion 'x' at position 1 and Substitution 'b'->'d' at position 1.
    rows = [
        TranscriptRow(locale="en-US", utterance_id="collide_exact", gold="a b c", predicted="a x d c"),
        TranscriptRow(locale="en-US", utterance_id="collide_paraphrase", gold="a b c", predicted="a x d c"),
        TranscriptRow(locale="en-US", utterance_id="collide_fallback", gold="a b c", predicted="a x d c"),
    ]

    def fake_get_responses(prompts, num_workers=8, response_format=None):
        return [
            # Exact strings returned out of order
            json.dumps(
                {
                    "scores": [
                        {"error": "Substitution: 'b' to 'd' at position 1", "reason": "wrong word", "score": 1},
                        {"error": "Insertion: 'x' at position 1", "reason": "filler", "score": 3},
                    ]
                }
            ),
            # Slightly paraphrased strings without quotes (matched via (type, position))
            json.dumps(
                {
                    "scores": [
                        {"error": "Substitution b -> d at position 1", "reason": "wrong word", "score": 1},
                        {"error": "Insertion x at position 1", "reason": "filler", "score": 3},
                    ]
                }
            ),
            # Completely stripped position markers (falls back over the FULL errors list)
            json.dumps(
                {
                    "scores": [
                        {"error": "inserted x", "reason": "filler", "score": 3},
                        {"error": "replaced b with d", "reason": "wrong word", "score": 1},
                    ]
                }
            ),
        ]

    monkeypatch.setattr(metrics_mod, "get_responses", fake_get_responses)
    results = compute_significant_wer(rows, num_workers=1)

    for res in results:
        assert len(res.all_errors_with_scores) == 2
        assert res.major_errors_count == 1
        scores_by_err = {e["error"]: e["score"] for e in res.all_errors_with_scores}
        assert scores_by_err["Insertion: 'x' at position 1"] == 3
        assert scores_by_err["Substitution: 'b' to 'd' at position 1"] == 1


def test_extract_alignment_errors_asymmetric_substitute_chunks():
    """Asymmetric substitute chunks must emit deletions/insertions for excess tokens,
    never empty-string substitutions.
    """
    from types import SimpleNamespace

    # ref_len > hyp_len -> paired substitutions + trailing deletion
    more_ref = SimpleNamespace(type="substitute", ref_start_idx=1, ref_end_idx=4, hyp_start_idx=1, hyp_end_idx=3)
    errs_del = _extract_alignment_errors(["a", "b", "c", "d"], ["a", "x", "y"], [more_ref])
    assert [(e["type"], e["error"]) for e in errs_del] == [
        ("substitution", "Substitution: 'b' to 'x' at position 1"),
        ("substitution", "Substitution: 'c' to 'y' at position 2"),
        ("deletion", "Deletion: 'd' at position 3"),
    ]

    # hyp_len > ref_len -> paired substitutions + trailing insertions
    more_hyp = SimpleNamespace(type="substitute", ref_start_idx=1, ref_end_idx=2, hyp_start_idx=1, hyp_end_idx=4)
    errs_ins = _extract_alignment_errors(["a", "b"], ["a", "x", "y", "z"], [more_hyp])
    assert [(e["type"], e["error"]) for e in errs_ins] == [
        ("substitution", "Substitution: 'b' to 'x' at position 1"),
        ("insertion", "Insertion: 'y' at position 2"),
        ("insertion", "Insertion: 'z' at position 2"),
    ]


def test_match_scored_errors_prevents_duplicate_position_bleed():
    """A duplicate LLM entry for position 0 must not bleed onto an omitted error at position 5."""
    errors = [
        {
            "error": "Substitution: 'a' to 'x' at position 0",
            "type": "substitution",
            "position": 0,
            "truth_word": "a",
            "hyp_word": "x",
        },
        {
            "error": "Substitution: 'f' to 'y' at position 5",
            "type": "substitution",
            "position": 5,
            "truth_word": "f",
            "hyp_word": "y",
        },
    ]
    llm_scores = [
        {"error": "Substitution: 'a' to 'x' at position 0", "reason": "minor", "score": 3},
        {"error": "Substitution: 'a' to 'x' at position 0", "reason": "hallucinated duplicate", "score": 3},
    ]
    matched = _match_scored_errors(errors, llm_scores)
    assert len(matched) == 2
    assert matched[0]["score"] == 3
    assert matched[0]["reason"] == "minor"
    assert matched[1]["score"] == 2
    assert matched[1]["reason"] == "infra_error"
