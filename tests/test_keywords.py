"""Tests for the keyword-contrast machinery."""

import json

import pytest

from stylebench import keywords
from stylebench.corpus import load_corpora


def story(sid, prompt="P", text=None):
    return {
        "story_id": sid,
        "prompt": prompt,
        "original_story": "H " + sid if text is None else text,
        "original_word_count": 2,
    }


def generation(model, sid, text=None):
    return {
        "story_id": sid,
        "model": model,
        "generated_story": "M " + sid if text is None else text,
        "generated_word_count": 2,
        "generated_at": "2026-01-01T00:00:00+00:00",
    }


def make_corpus(tmp_path, stories, generations):
    stories_dir = tmp_path / "stories"
    stories_dir.mkdir(parents=True, exist_ok=True)
    for s in stories:
        (stories_dir / f"{s['story_id']}.json").write_text(json.dumps(s), encoding="utf-8")
    for model, g in generations:
        gen_dir = tmp_path / "generations" / model
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / f"{g['story_id']}.json").write_text(json.dumps(g), encoding="utf-8")


def args(tmp_path, **overrides):
    base = dict(
        data_root=tmp_path, models=None, against="human", pooled=False,
        all_pairs=False, top_k=30, min_count=1, smoothing=0.1, lemmatize=False,
        strip_stopwords=False, case_sensitive=False, skip_prompt=True,
        output=None,
    )
    base.update(overrides)
    import argparse

    return argparse.Namespace(**base)


def test_extract_words_merges_informal_contractions():
    # Spaced contractions (straight or curly apostrophes) join into one token
    # before tokenizing, like the original script.
    tokens = keywords.extract_words("I 'm gon na do it — don ' t stop")
    assert tokens == ["i'm", "gonna", "do", "it", "don't", "stop"]


def test_extract_words_merges_spaced_curly_apostrophes():
    # The human corpus contains "I ’ m"-style artifacts from Reddit.
    tokens = keywords.extract_words("I \u2019 m sure they \u2019 ve won")
    assert tokens == ["i'm", "sure", "they've", "won"]


def test_extract_words_keeps_hyphens_and_strips_stopwords():
    tokens = keywords.extract_words("The short-term deal", strip_stopwords=True)
    assert tokens == ["short-term", "deal"]


def test_keyword_scores_rank_by_log_odds():
    counter_a = keywords.group_counters(["cookie cookie cookie memory"])
    counter_b = keywords.group_counters(["memory memory chestnut chestnut"])
    rows, total_a, total_b = keywords.keyword_scores(counter_a, counter_b)
    assert total_a == 4 and total_b == 4
    top_a = rows[0]["word"]
    top_b = rows[-1]["word"]
    # "cookie" exists only in A; "chestnut" only in B.
    assert top_a == "cookie" and rows[0]["relative_freq"] is None
    assert top_b == "chestnut" and rows[-1]["relative_freq"] == 0.0


def test_pooled_contrast_dedupes_human_stories(tmp_path):
    make_corpus(
        tmp_path,
        [story("s1", text="memory " * 10)],
        [("m1", generation("m1", "s1", text="cookie " * 10)),
         ("m2", generation("m2", "s1", text="chestnut " * 10))],
    )
    results = keywords.run_keywords(args(tmp_path, pooled=True))
    # The human side must count "memory" once, not once per model copy.
    contrast = results["contrasts"][0]
    assert contrast["n_texts_b"] == 1
    assert contrast["n_tokens_b"] == 10


def test_against_model_restricts_to_shared_prompts(tmp_path):
    make_corpus(
        tmp_path,
        [story("s1", text="memory " * 5), story("s2", text="story " * 5)],
        [("m1", generation("m1", "s1", text="cookie " * 5)),
         ("m1", generation("m1", "s2", text="biscuit " * 5)),
         ("m2", generation("m2", "s1", text="chestnut " * 5))],
    )
    results = keywords.run_keywords(args(tmp_path, models="m1,m2", against="m2"))
    # m1 vs m2 on the intersection {s1} only.
    contrast = results["contrasts"][0]
    assert (contrast["group_a"], contrast["group_b"]) == ("m1", "m2")
    assert contrast["n_texts_a"] == 1 and contrast["n_texts_b"] == 1
    words = {r["word"] for r in contrast["characteristic_a"] + contrast["characteristic_b"]}
    assert "biscuit" not in words  # s2's text must not leak in
    assert "cookie" in words and "chestnut" in words


def test_against_unknown_model_errors(tmp_path):
    make_corpus(tmp_path, [story("s1")], [("m1", generation("m1", "s1"))])
    with pytest.raises(SystemExit):
        keywords.run_keywords(args(tmp_path, models="m1", against="nope"))


def test_all_pairs_covers_every_combination(tmp_path):
    make_corpus(
        tmp_path,
        [story("s1", text="memory " * 5), story("s2", text="story " * 5)],
        [("m1", generation("m1", "s1", text="cookie " * 5)),
         ("m1", generation("m1", "s2", text="biscuit " * 5)),
         ("m2", generation("m2", "s1", text="chestnut " * 5))],
    )
    results = keywords.run_keywords(args(tmp_path, all_pairs=True))
    pairs = {(c["group_a"], c["group_b"]) for c in results["contrasts"]}
    assert pairs == {
        ("m1", "human"), ("m2", "human"), ("m1", "m2"),
    }
    m1_m2 = next(c for c in results["contrasts"] if (c["group_a"], c["group_b"]) == ("m1", "m2"))
    assert m1_m2["n_texts_a"] == 1  # intersection {s1} only


def test_pooled_and_all_pairs_conflict(tmp_path):
    make_corpus(tmp_path, [story("s1")], [("m1", generation("m1", "s1"))])
    with pytest.raises(SystemExit):
        keywords.run_keywords(args(tmp_path, pooled=True, all_pairs=True))


def test_cli_command_dispatch(tmp_path):
    from stylebench.cli import parse_args

    assert parse_args([]).command == "metrics"
    assert parse_args(["--metric", "mattr"]).command == "metrics"
    assert parse_args(["keywords", "--against", "human"]).command == "keywords"
