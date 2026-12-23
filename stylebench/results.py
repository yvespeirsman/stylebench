"""Reading and writing the per-document results files.

Results files are JSON Lines (one JSON object per line, `.jsonl`) so a
run can append to them as it goes. Three record types appear:

    {"type": "meta", "time": ..., "data_root": ...,
     "metrics": [{"name": ..., "description": ..., "options": {...}}]}
    {"type": "document", "model": ..., "text_source": ..., "story_id": ...,
     "path": ..., "values": {"<metric>": {"<value>": number}}}
    {"type": "aggregate", "model": ..., "text_source": ...,
     "n_documents": ..., "aggregate": {"<metric>": {"<value>": {...}}}}

Every scored document is appended and flushed right after it is scored,
so an interrupted run keeps everything scored so far. A run into an
existing file skips documents already present for that group (matched by
model, text source, and story id) and scores only the rest, so reruns
resume and extend cleanly; delete the file to rescore from scratch.
Aggregate records snapshot their group at the end of the run that wrote
them; recompute aggregates from the document lines rather than trusting
a possibly older snapshot.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Iterator


def read_records(path) -> Iterator[dict]:
    """Yield every record in a results file, skipping blank lines."""
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_documents(path) -> Iterator[dict]:
    """Yield only the document records of a results file."""
    for record in read_records(path):
        if record.get("type") == "document":
            yield record


def document_key(model: str, text_source: str, story_id: str) -> tuple[str, str, str]:
    """A document's identity: its group and the story it was written for."""
    return (model, text_source, story_id)


class ResultsWriter:
    """Appends a run's results to a JSONL file, one line per document.

    Opens the file for appending (creating it if needed) and logs a meta
    record for the run. Documents already in the file are kept in memory,
    so a run can include them in its aggregates without rescoring them.
    """

    def __init__(self, path, metrics: list, data_root: str):
        self.path = Path(path)
        self.existing: dict[tuple[str, str, str], dict] = {}
        if self.path.exists() and self.path.stat().st_size > 0:
            for record in read_documents(self.path):
                key = document_key(
                    record["model"], record["text_source"], record["story_id"]
                )
                self.existing.setdefault(key, record)
        self.appended = 0
        self._fh = self.path.open("a", encoding="utf-8")
        self._write(
            {
                "type": "meta",
                "time": datetime.now().isoformat(timespec="seconds"),
                "data_root": data_root,
                "metrics": [
                    {"name": m.name, "description": m.description, "options": m.options}
                    for m in metrics
                ],
            }
        )

    def has(self, model: str, text_source: str, story_id: str) -> bool:
        """Whether this document is already in the file."""
        return document_key(model, text_source, story_id) in self.existing

    def stored_document(self, model: str, text_source: str, story_id: str) -> dict:
        """A previously scored document, in score_group's record shape."""
        record = self.existing[document_key(model, text_source, story_id)]
        return {k: record[k] for k in ("story_id", "path", "values")}

    def append_document(self, model: str, text_source: str, record: dict) -> None:
        """Append one scored document and flush, so no work is ever lost."""
        self._write(
            {"type": "document", "model": model, "text_source": text_source, **record}
        )
        self.existing[document_key(model, text_source, record["story_id"])] = record
        self.appended += 1

    def append_group(self, group: dict) -> None:
        """Append the group's aggregate snapshot, after its documents."""
        self._write(
            {"type": "aggregate", **{k: v for k, v in group.items() if k != "documents"}}
        )

    def _write(self, record: dict) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
        print(
            f"  {self.path}: appended {self.appended} document(s), "
            f"{len(self.existing) - self.appended} already present"
        )
