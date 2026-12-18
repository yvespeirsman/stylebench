"""Tests for the split-corpus loader."""

import json

from stylebench.corpus import load_corpora, load_stories


def make_corpus(tmp_path, stories, generations):
    """stories: list of dicts; generations: list of (model, dict)."""
    stories_dir = tmp_path / "stories"
    stories_dir.mkdir(parents=True)
    for story in stories:
        path = stories_dir / f"{story['story_id']}.json"
        path.write_text(json.dumps(story), encoding="utf-8")
    for model, generation in generations:
        gen_dir = tmp_path / "generations" / model
        gen_dir.mkdir(parents=True, exist_ok=True)
        path = gen_dir / f"{generation['story_id']}.json"
        path.write_text(json.dumps(generation), encoding="utf-8")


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


def test_join_of_story_and_generations(tmp_path):
    make_corpus(
        tmp_path,
        [story("s1"), story("s2")],
        [
            ("m1", generation("m1", "s1")),
            ("m1", generation("m1", "s2")),
            ("m2", generation("m2", "s1")),
        ],
    )
    corpora = load_corpora(tmp_path)
    assert [c.model for c in corpora] == ["m1", "m2"]

    m1 = corpora[0]
    assert len(m1.stories) == 2
    pair = m1.stories[0]
    assert pair.story_id == "s1"
    assert pair.prompt == "P"
    assert pair.human_text == "H s1"
    assert pair.model_text == "M s1"
    assert pair.model == "m1"


def test_model_baseline_uses_only_joined_stories(tmp_path):
    # m2 generated only s1; its human group is only s1, even though s2 exists.
    make_corpus(
        tmp_path,
        [story("s1"), story("s2")],
        [("m1", generation("m1", "s1")), ("m1", generation("m1", "s2")),
         ("m2", generation("m2", "s1"))],
    )
    m2 = load_corpora(tmp_path)[1]
    assert [s.story_id for s in m2.stories] == ["s1"]


def test_generation_without_story_is_skipped_with_warning(tmp_path, capsys):
    make_corpus(
        tmp_path,
        [story("s1")],
        [("m1", generation("m1", "s1")), ("m1", generation("m1", "ghost"))],
    )
    m1 = load_corpora(tmp_path)[0]
    assert [s.story_id for s in m1.stories] == ["s1"]
    assert "ghost" in capsys.readouterr().err


def test_model_filter(tmp_path):
    make_corpus(
        tmp_path,
        [story("s1")],
        [("m1", generation("m1", "s1")), ("m2", generation("m2", "s1"))],
    )
    corpora = load_corpora(tmp_path, models=["m2"])
    assert [c.model for c in corpora] == ["m2"]


def test_load_stories_keys_by_story_id(tmp_path):
    make_corpus(tmp_path, [story("s1"), story("s2")], [])
    stories = load_stories(tmp_path)
    assert set(stories) == {"s1", "s2"}
