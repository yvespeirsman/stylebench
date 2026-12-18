#!/usr/bin/env python3
"""Fetch prompts from euclaise/writingprompts and generate matching stories via OpenRouter.

Writes the split corpus layout: the prompt and human original story are
stored once in `stories/<story_id>.json`; each model's generated story goes
to `generations/<model>/<story_id>.json`.
"""

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from datasets import load_dataset


OPENROUTER_URL = "https://openrouter.ai/api/v1/responses"
MODEL = "gpt-6-luna"


def detokenize(text: str) -> str:
    """Convert Penn-Treebank-style tokens back into readable text.

    Examples:
        "was n't" -> "wasn't"
        "I 'm"    -> "I'm"
        `` word '' -> "word"
    """
    # Merge n't with preceding word (e.g., "do n't" -> "don't")
    text = re.sub(r"(\w)\s+(n't)\b", r"\1\2", text)
    # Merge other contractions (e.g., "it 's", "you 're", "I 've")
    text = re.sub(r"(\w)\s+('s|'re|'ve|'ll|'m|'d)\b", r"\1\2", text)
    # Convert double backtick/quote tokens to regular double quotes,
    # keeping a little breathing room after commas before opening quotes.
    text = re.sub(r"\s*``\s*", ' "', text)
    text = re.sub(r"\s*''\s*", '" ', text)
    # Remove space before sentence punctuation
    text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
    # Remove space after opening brackets
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    # Tidy up leftover spaces around quotes
    text = re.sub(r'\s+"', '"', text)
    text = re.sub(r'"\s+', '" ', text)
    # Collapse multiple spaces and trim
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_count(text: str) -> int:
    """Return a rough word count for the given text."""
    return len(re.findall(r"\b\w+\b", text))


def extract_text(response_json: dict) -> str:
    """Extract generated text from an OpenRouter Responses API payload."""
    # New Responses API shape
    for item in response_json.get("output", []):
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    return part.get("text", "").strip()
            # Fallback: content may be a list of text dicts
            for part in item.get("content", []):
                if "text" in part:
                    return part["text"].strip()

    # Chat-completions-like fallback
    for choice in response_json.get("choices", []):
        message = choice.get("message", {})
        if "content" in message:
            return message["content"].strip()

    raise RuntimeError(f"Could not extract text from response: {response_json}")


def generate_story(api_key: str, model: str, prompt: str, target_words: int, retries: int = 3) -> str:
    """Ask an OpenRouter model to write a story of roughly target_words words."""
    full_prompt = (
        "Write a short story in response to the following prompt.\n"
        f"Prompt: {prompt}\n"
        f"The story should be approximately {target_words} words long. "
        f"Respond with only the story text and nothing else."
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "input": full_prompt,
    }

    last_error = None
    for attempt in range(retries):
        try:
            response = requests.post(
                OPENROUTER_URL,
                headers=headers,
                data=json.dumps(payload),
                timeout=120,
            )
            response.raise_for_status()
            return extract_text(response.json())
        except Exception as exc:
            last_error = exc
            wait = 2**attempt
            print(f"  Generation failed (attempt {attempt + 1}/{retries}): {exc}. Retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"Failed to generate story after {retries} attempts: {last_error}")


def story_id(prompt: str) -> str:
    """Return a short, stable identifier for a story based on its prompt."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def generation_dir_name(model: str) -> str:
    """Directory name for a model's generations: the slug's last component.

    OpenRouter slugs contain a provider prefix (e.g.
    "mistralai/mistral-5-flash"); a slash would nest directories below
    generations/, so only the model name is used. The full slug is kept
    in each generation file's "model" field.
    """
    return model.split("/")[-1]


def fetch_and_generate(
    dataset_name: str = "euclaise/writingprompts",
    num_stories: int = 10,
    model: str = MODEL,
    output_dir: Path | str | None = None,
):
    """Fetch prompts and original stories, then generate LLM stories via OpenRouter.

    Writes the split corpus layout:

        <output_dir>/stories/<story_id>.json               prompt + original story
        <output_dir>/generations/<model>/<story_id>.json   this model's generation
    """

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Please set the OPENROUTER_API_KEY environment variable."
        )

    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "writingprompts"
    else:
        output_dir = Path(output_dir)
    stories_dir = output_dir / "stories"
    generations_dir = output_dir / "generations" / generation_dir_name(model)
    stories_dir.mkdir(parents=True, exist_ok=True)
    generations_dir.mkdir(parents=True, exist_ok=True)

    existing_ids = {
        p.stem for p in generations_dir.glob("*.json") if p.is_file()
    }
    if existing_ids:
        print(f"Found {len(existing_ids)} existing generation(s) in {generations_dir.resolve()}")

    print(f"Loading dataset '{dataset_name}' (streaming)...")
    dataset = load_dataset(dataset_name, streaming=True)

    first_split_name = next(iter(dataset.keys()))
    split = dataset[first_split_name]
    print(f"Using split: {first_split_name}")

    results = []
    skipped = 0
    already_present = 0
    for row in split:
        if len(results) >= num_stories:
            break

        prompt = detokenize(row["prompt"])
        original_story = detokenize(row["story"])
        sid = story_id(prompt)

        if sid in existing_ids:
            already_present += 1
            continue

        target_words = word_count(original_story)

        if target_words > 1000:
            skipped += 1
            print(f"  Skipping story ({target_words} words > 1000).")
            continue

        print(f"\n[{len(results) + 1}/{num_stories}] Prompt: {prompt.strip()[:120]}...")
        print(f"    Original story word count: {target_words}")

        generated_story = generate_story(api_key, model, prompt, target_words)
        generated_words = word_count(generated_story)
        generated_at = datetime.now(timezone.utc).isoformat()
        print(f"    Generated story word count: {generated_words}")

        story_data = {
            "story_id": sid,
            "prompt": prompt,
            "original_story": original_story,
            "original_word_count": target_words,
        }
        generation_data = {
            "story_id": sid,
            "model": model,
            "generated_story": generated_story,
            "generated_word_count": generated_words,
            "generated_at": generated_at,
        }

        story_file = stories_dir / f"{sid}.json"
        if story_file.exists():
            print(f"    Story file already present: {story_file.name}")
        else:
            with open(story_file, "w", encoding="utf-8") as f:
                json.dump(story_data, f, indent=2, ensure_ascii=False)

        output_file = generations_dir / f"{sid}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(generation_data, f, indent=2, ensure_ascii=False)

        results.append(story_data)
        existing_ids.add(sid)
        print(f"    Saved to {output_file.name}")

    if already_present:
        print(f"\nSkipped {already_present} story/ies already present in output directory.")
    if skipped:
        print(f"Skipped {skipped} story/ies longer than 1000 words.")

    print(f"\nSaved {len(results)} new generation(s) to {generations_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate LLM stories from the euclaise/writingprompts dataset."
    )
    parser.add_argument(
        "-n",
        "--num-stories",
        type=int,
        default=int(os.environ.get("NUM_STORIES", "10")),
        help="Number of stories to generate (default: 10 or NUM_STORIES env var).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("MODEL", MODEL),
        help="OpenRouter model to use (default: gpt-6-luna or MODEL env var).",
    )
    args = parser.parse_args()

    fetch_and_generate(num_stories=args.num_stories, model=args.model)
