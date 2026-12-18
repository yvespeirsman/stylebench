"""Tests that fetch_writingprompts writes the split corpus layout.

The OpenRouter API and the HF dataset are stubbed, so these tests make no
network calls and cost nothing.
"""

import json

from scripts import fetch_writingprompts as fetch


class FakeSplit:
    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)


class FakeDataset:
    def __init__(self, rows):
        self._split = FakeSplit(rows)

    def keys(self):
        return ["train"]

    def __getitem__(self, name):
        return self._split


ROWS = [
    {"prompt": "Write about a cat. It was a dark night.", "story": "The cat waited."},
    {"prompt": "Write about the sea. Waves crashed.", "story": "The sea roared."},
    {"prompt": "Write about a key. It fit the lock.", "story": "The key turned."},
]


def patch_pipeline(monkeypatch, rows=ROWS, generated="A generated story."):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(fetch, "load_dataset", lambda name, streaming=True: FakeDataset(rows))
    monkeypatch.setattr(
        fetch, "generate_story",
        lambda api_key, model, prompt, target_words, retries=3: generated,
    )


def test_fetch_writes_split_layout(tmp_path, monkeypatch):
    patch_pipeline(monkeypatch)
    fetch.fetch_and_generate(num_stories=2, model="test-a", output_dir=tmp_path)

    assert len(list((tmp_path / "stories").glob("*.json"))) == 2
    assert len(list((tmp_path / "generations" / "test-a").glob("*.json"))) == 2

    sid = fetch.story_id(ROWS[0]["prompt"])
    story = json.loads((tmp_path / "stories" / f"{sid}.json").read_text())
    generation = json.loads(
        (tmp_path / "generations" / "test-a" / f"{sid}.json").read_text()
    )
    assert story["original_story"] == "The cat waited."
    assert story["prompt"].startswith("Write about a cat.")
    assert "original_word_count" in story
    # No human fields in the generation, no generated fields in the story.
    assert not {"generated_story", "model", "generated_at"} & set(story)
    assert not {"prompt", "original_story"} & set(generation)
    assert generation["model"] == "test-a"
    assert generation["generated_story"] == "A generated story."


def test_rerun_is_idempotent(tmp_path, monkeypatch):
    patch_pipeline(monkeypatch, rows=ROWS[:2])
    fetch.fetch_and_generate(num_stories=2, model="test-a", output_dir=tmp_path)
    before = {p.name: p.read_text() for p in (tmp_path / "stories").glob("*.json")}

    # Every prompt already has a generation, so nothing new is fetched.
    fetch.fetch_and_generate(num_stories=2, model="test-a", output_dir=tmp_path)

    after = {p.name: p.read_text() for p in (tmp_path / "stories").glob("*.json")}
    assert before == after
    assert len(list((tmp_path / "generations" / "test-a").glob("*.json"))) == 2


def test_second_model_does_not_duplicate_stories(tmp_path, monkeypatch):
    patch_pipeline(monkeypatch)
    fetch.fetch_and_generate(num_stories=2, model="test-a", output_dir=tmp_path)
    fetch.fetch_and_generate(num_stories=2, model="test-b", output_dir=tmp_path)

    assert len(list((tmp_path / "stories").glob("*.json"))) == 2
    assert len(list((tmp_path / "generations" / "test-a").glob("*.json"))) == 2
    assert len(list((tmp_path / "generations" / "test-b").glob("*.json"))) == 2


def test_slugged_model_uses_flat_generation_dir(tmp_path, monkeypatch):
    patch_pipeline(monkeypatch)
    fetch.fetch_and_generate(
        num_stories=1, model="mistralai/mistral-5-flash", output_dir=tmp_path
    )

    generations = list((tmp_path / "generations" / "mistral-5-flash").glob("*.json"))
    assert len(generations) == 1
    assert not (tmp_path / "generations" / "mistralai").exists()
    generation = json.loads(generations[0].read_text())
    assert generation["model"] == "mistralai/mistral-5-flash"


def test_existing_story_file_is_never_overwritten(tmp_path, monkeypatch):
    patch_pipeline(monkeypatch)
    sid = fetch.story_id(ROWS[0]["prompt"])
    story_file = tmp_path / "stories" / f"{sid}.json"
    story_file.parent.mkdir(parents=True)
    story_file.write_text(json.dumps({"story_id": sid, "original_story": "CANARY"}))

    fetch.fetch_and_generate(num_stories=3, model="test-a", output_dir=tmp_path)

    preserved = json.loads(story_file.read_text())
    assert preserved["original_story"] == "CANARY"
    # The generation for that prompt is still written.
    assert (tmp_path / "generations" / "test-a" / f"{sid}.json").exists()
