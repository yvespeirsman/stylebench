"""Tests for the JSONL results writer and readers.

The writer must append every document right after it is scored (so an
interrupted run loses nothing) and must skip documents an earlier run
already scored, so reruns resume and extend cleanly.
"""

import json
import math

from stylebench.cli import parse_args, run
from stylebench.results import ResultsWriter, read_documents, read_records

from test_corpus import generation, make_corpus, story


def cli_args(tmp_path, output, *extra):
    return parse_args(
        ["--metric", "mean-word-length", "--data-root", str(tmp_path),
         "--output", str(output), *extra]
    )


def corpus(tmp_path):
    make_corpus(
        tmp_path,
        [story("s1"), story("s2")],
        [("m1", generation("m1", "s1")), ("m1", generation("m1", "s2"))],
    )


def test_writer_appends_and_flushes_each_document(tmp_path):
    out = tmp_path / "results.jsonl"
    writer = ResultsWriter(out, [], ".")
    writer.append_document(
        "m1", "generated", {"story_id": "s1", "path": "x", "values": {"a": 1.0}}
    )
    # Before any close, the line is already on disk: a crash loses nothing.
    lines = out.read_text().splitlines()
    assert len(lines) == 2  # meta + the one document
    assert json.loads(lines[0])["type"] == "meta"
    assert json.loads(lines[1])["story_id"] == "s1"
    writer.close()


def test_run_writes_meta_documents_and_aggregates(tmp_path):
    corpus(tmp_path)
    out = tmp_path / "results.jsonl"
    run(cli_args(tmp_path, out))

    records = list(read_records(out))
    assert records[0]["type"] == "meta"
    assert records[0]["metrics"][0]["name"] == "mean-word-length"
    assert records[0]["data_root"] == str(tmp_path)
    assert sum(r["type"] == "document" for r in records) == 4  # 2 human + 2 generated
    assert sum(r["type"] == "aggregate" for r in records) == 2  # one per group

    docs = list(read_documents(out))
    assert {(d["model"], d["text_source"]) for d in docs} == {
        ("human", "human"),
        ("m1", "generated"),
    }
    assert all("mean-word-length" in d["values"] for d in docs)


def test_rerun_skips_scored_documents(tmp_path, capsys):
    corpus(tmp_path)
    out = tmp_path / "results.jsonl"
    run(cli_args(tmp_path, out))
    n_docs = sum(1 for r in read_records(out) if r["type"] == "document")

    results = run(cli_args(tmp_path, out))  # same command again

    records = list(read_records(out))
    assert sum(r["type"] == "document" for r in records) == n_docs  # nothing rescored
    assert sum(r["type"] == "meta" for r in records) == 2  # one meta line per run
    # The rerun's report is still complete: skipped documents are restored
    # from the file, not dropped.
    assert all(g["n_documents"] == 2 for g in results["groups"])
    output = capsys.readouterr().out
    assert "Resuming" in output
    assert "appended 0 document(s)" in output


def test_interrupted_run_is_resumed_and_extended(tmp_path):
    make_corpus(
        tmp_path,
        [story("s1"), story("s2")],
        [("m1", generation("m1", "s1")), ("m1", generation("m1", "s2")),
         ("m2", generation("m2", "s1")), ("m2", generation("m2", "s2"))],
    )
    out = tmp_path / "results.jsonl"
    # A "crashed" run that only got through m1's generated stories.
    run(cli_args(tmp_path, out, "--texts", "generated", "--models", "m1"))
    before = list(read_documents(out))

    results = run(cli_args(tmp_path, out))  # the full run over all groups

    after = list(read_documents(out))
    assert len(after) == len(before) + 4  # human s1, s2 + m2's two stories
    assert [d for d in after if d["model"] == "m1" and d["text_source"] == "generated"] == before
    groups = {(g["model"], g["text_source"]): g["n_documents"] for g in results["groups"]}
    assert groups == {
        ("human", "human"): 2,
        ("m1", "generated"): 2,
        ("m2", "generated"): 2,
    }


def test_nan_values_round_trip_through_jsonl(tmp_path):
    make_corpus(tmp_path, [story("s1", text="")], [("m1", generation("m1", "s1", text=""))])
    out = tmp_path / "results.jsonl"
    run(cli_args(tmp_path, out))

    for doc in read_documents(out):
        block = doc["values"]["mean-word-length"]
        assert math.isnan(block["mean_word_length"])
        assert block["n_tokens"] == 0
