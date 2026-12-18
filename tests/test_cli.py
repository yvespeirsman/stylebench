"""Tests for the CLI runner's group structure."""

from stylebench.cli import parse_args, print_report, run

from test_corpus import generation, make_corpus, story


def cli_args(tmp_path, *extra):
    return parse_args(
        ["--metric", "mean-word-length", "--data-root", str(tmp_path), *extra]
    )


def test_human_baseline_is_one_pooled_group(tmp_path, capsys):
    # m1 generated s1+s2, m2 generated s1+s3; the human baseline is the
    # union of their baselines, scored once — not one row per model.
    make_corpus(
        tmp_path,
        [story("s1"), story("s2"), story("s3")],
        [
            ("m1", generation("m1", "s1")),
            ("m1", generation("m1", "s2")),
            ("m2", generation("m2", "s1")),
            ("m2", generation("m2", "s3")),
        ],
    )
    results = run(cli_args(tmp_path))
    assert [(g["model"], g["text_source"]) for g in results["groups"]] == [
        ("human", "human"),
        ("m1", "generated"),
        ("m2", "generated"),
    ]
    human = results["groups"][0]
    assert human["n_documents"] == 3
    assert sorted(d["story_id"] for d in human["documents"]) == ["s1", "s2", "s3"]

    print_report(results)
    out = capsys.readouterr().out
    assert len([line for line in out.splitlines() if line.startswith("human ")]) == 1


def test_texts_filter_selects_groups(tmp_path):
    make_corpus(tmp_path, [story("s1")], [("m1", generation("m1", "s1"))])
    human = run(cli_args(tmp_path, "--texts", "human"))
    assert [(g["model"], g["text_source"]) for g in human["groups"]] == [
        ("human", "human")
    ]
    generated = run(cli_args(tmp_path, "--texts", "generated"))
    assert [(g["model"], g["text_source"]) for g in generated["groups"]] == [
        ("m1", "generated")
    ]
