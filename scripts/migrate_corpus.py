#!/usr/bin/env python3
"""Migrate `writingprompts/` from per-model story files to the split layout.

Old layout (human text duplicated in every model directory):

    writingprompts/<model>/<story_id>.json

New layout (human text stored once, generations per model):

    writingprompts/stories/<story_id>.json               prompt + original_story
    writingprompts/generations/<model>/<story_id>.json   one model's generated story

Every field of the old files is preserved, split by ownership. After
copying, every new file is verified field-by-field against its source;
`--prune` removes the old model directories only after verification
passed for every file.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "writingprompts"

# Keys of the old combined files, split by which file owns them.
STORY_KEYS = ("story_id", "prompt", "original_story", "original_word_count")
GENERATION_KEYS = ("story_id", "model", "generated_story", "generated_word_count", "generated_at")

SPECIAL_DIRS = ("stories", "generations")


def split_doc(doc: dict):
    """Split an old combined story file into its two new files."""
    story = {k: doc[k] for k in STORY_KEYS if k in doc}
    generation = {k: doc[k] for k in GENERATION_KEYS if k in doc}
    unknown = [k for k in doc if k not in STORY_KEYS and k not in GENERATION_KEYS]
    return story, generation, unknown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Corpus root holding the old per-model directories.",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Delete the old model directories after verification passed.",
    )
    args = parser.parse_args()
    data_root = args.data_root

    old_dirs = sorted(
        d for d in data_root.iterdir()
        if d.is_dir() and d.name not in SPECIAL_DIRS
    )
    if not old_dirs:
        raise SystemExit(f"No old model directories found under {data_root}")
    print(f"Old model directories: {', '.join(d.name for d in old_dirs)}")

    stories_dir = data_root / "stories"
    generations_dir = data_root / "generations"
    stories_dir.mkdir(exist_ok=True)

    migrated = deduped = conflicts = unknown_key_files = 0
    unknown_keys: set[str] = set()
    story_conflicts: list[str] = []

    for model_dir in old_dirs:
        gen_dir = generations_dir / model_dir.name
        gen_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(model_dir.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            story, generation, unknown = split_doc(doc)
            if unknown:
                unknown_key_files += 1
                unknown_keys.update(unknown)
                # Unknown fields are treated as corpus-level: keep them in
                # the story file if it does not exist yet.
                story.update({k: doc[k] for k in unknown})

            story_path = stories_dir / f"{path.stem}.json"
            if story_path.exists():
                deduped += 1
                existing = json.loads(story_path.read_text(encoding="utf-8"))
                differing = [k for k in story if k in existing and existing[k] != story[k]]
                if differing:
                    conflicts += 1
                    story_conflicts.append(f"{path.stem}: {', '.join(differing)}")
            else:
                story_path.write_text(
                    json.dumps(story, indent=2, ensure_ascii=False), encoding="utf-8"
                )

            gen_path = gen_dir / f"{path.stem}.json"
            gen_path.write_text(
                json.dumps(generation, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            migrated += 1

    if unknown_keys:
        print(f"WARNING: {unknown_key_files} files had unknown keys {sorted(unknown_keys)}; "
              f"kept in the story files.")
    print(f"Migrated {migrated} files; {deduped} human stories deduplicated.")
    if story_conflicts:
        print(f"WARNING: {conflicts} human stories differed between model directories "
              f"(kept the first copy):")
        for line in story_conflicts[:10]:
            print(f"  {line}")

    # Verify: every field of every old file must equal its new counterpart.
    failures = []
    for model_dir in old_dirs:
        for path in sorted(model_dir.glob("*.json")):
            old = json.loads(path.read_text(encoding="utf-8"))
            story_path = stories_dir / f"{path.stem}.json"
            gen_path = generations_dir / model_dir.name / f"{path.stem}.json"
            if not story_path.exists() or not gen_path.exists():
                failures.append(f"{path}: missing new file")
                continue
            new_story = json.loads(story_path.read_text(encoding="utf-8"))
            new_gen = json.loads(gen_path.read_text(encoding="utf-8"))
            merged = {**new_story, **new_gen}
            for key, value in old.items():
                if key not in merged:
                    failures.append(f"{path}: key {key!r} lost")
                elif merged[key] != value:
                    failures.append(f"{path}: key {key!r} changed")
    if failures:
        print(f"VERIFICATION FAILED for {len(failures)} files; not pruning.")
        for line in failures[:10]:
            print(f"  {line}")
        raise SystemExit(1)
    print(f"Verified all {migrated} files: every field preserved exactly.")

    if args.prune:
        for model_dir in old_dirs:
            shutil.rmtree(model_dir)
        print(f"Pruned old directories: {', '.join(d.name for d in old_dirs)}")
    else:
        print("Old directories kept; rerun with --prune to delete them.")


if __name__ == "__main__":
    main()
