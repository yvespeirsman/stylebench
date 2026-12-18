"""Pairwise keyword contrasts between writing groups.

Compares word frequencies between two text groups and reports the words
most characteristic of each side, ranked by log-odds with add-k
smoothing. Typical contrasts:

- each model's generated stories vs. its own human baseline;
- one model vs. another, restricted to the prompts both models generated;
- all generated stories vs. all unique human stories (pooled).

Ported from `scripts/compare_word_frequencies.py`, which worked on the
old per-model corpus layout; the tokenization pipeline is unchanged.
"""

import argparse
import math
from collections import Counter
from pathlib import Path

from stylebench.corpus import load_corpora
from stylebench.tokenization import words as tokenize_words

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "will",
    "would", "could", "should", "may", "might", "must", "shall", "can",
    "need", "dare", "ought", "used", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "through", "during", "before", "after",
    "above", "below", "between", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "just", "and", "but", "if",
    "or", "because", "while", "although", "though", "since", "until",
    "unless", "whether", "either", "neither", "both", "about", "against",
    "among", "around", "behind", "beyond", "down", "off", "over", "out",
    "up", "it", "its", "this", "that", "these", "those", "i", "me", "my",
    "myself", "we", "us", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "whose", "am", "s", "t",
}

_LEMMATIZER = None


def extract_words(
    text: str,
    *,
    case_insensitive: bool = True,
    lemmatize: bool = False,
    strip_stopwords: bool = False,
) -> list[str]:
    """Tokenize into normalized words, with the analysis options of the
    original keyword script.

    Delegates to the shared tokenizer, which normalizes curly quotes/dashes,
    joins spaced contractions ("don ' t", "I ’ m", "gon na"), keeps internal
    apostrophes/hyphens ("don't", "short-term"), and discards bare fragments
    like "'s".
    """
    tokens = tokenize_words(text, lowercase=case_insensitive)
    if lemmatize:
        tokens = _lemmatize(tokens)
    if strip_stopwords:
        tokens = [w for w in tokens if w.lower() not in _STOPWORDS]
    return tokens


def _lemmatize(tokens: list[str]) -> list[str]:
    """Lemmatize with POS tags (nltk, loaded on first use)."""
    global _LEMMATIZER
    import nltk

    if _LEMMATIZER is None:
        for resource in (
            "corpora/wordnet",
            "taggers/averaged_perceptron_tagger",
            "taggers/averaged_perceptron_tagger_eng",
        ):
            try:
                nltk.data.find(resource)
            except LookupError:
                nltk.download(resource.split("/")[-1], quiet=True)
        _LEMMATIZER = nltk.stem.WordNetLemmatizer()

    from nltk.corpus import wordnet

    def wordnet_pos(treebank_tag: str):
        if treebank_tag.startswith("J"):
            return wordnet.ADJ
        if treebank_tag.startswith("V"):
            return wordnet.VERB
        if treebank_tag.startswith("R"):
            return wordnet.ADV
        return wordnet.NOUN

    return [_LEMMATIZER.lemmatize(w, wordnet_pos(t)) for w, t in nltk.pos_tag(tokens)]


def group_counters(texts, **options) -> Counter:
    """Aggregate word counts over a group of texts."""
    counter = Counter()
    for text in texts:
        counter.update(extract_words(text, **options))
    return counter


def keyword_scores(counter_a: Counter, counter_b: Counter, smoothing: float = 0.1):
    """Log-odds ranking of words between two groups.

    Returns (rows sorted by log_odds desc, total_a, total_b). A positive
    log-odds marks a word characteristic of group A; `relative_freq` is
    None when a word appears in only one group.
    """
    total_a = sum(counter_a.values())
    total_b = sum(counter_b.values())
    all_words = set(counter_a) | set(counter_b)

    rows = []
    for word in all_words:
        a, b = counter_a[word], counter_b[word]
        freq_a = (a + smoothing) / (total_a + smoothing * len(all_words))
        freq_b = (b + smoothing) / (total_b + smoothing * len(all_words))
        if b == 0 and a > 0:
            relative = None
        elif a == 0 and b > 0:
            relative = 0.0
        else:
            relative = (a / max(total_a, 1)) / (b / max(total_b, 1))
        rows.append({
            "word": word,
            "count_a": a,
            "count_b": b,
            "freq_a": a / max(total_a, 1),
            "freq_b": b / max(total_b, 1),
            "log_odds": math.log(freq_a / freq_b),
            "relative_freq": relative,
        })
    rows.sort(key=lambda r: r["log_odds"], reverse=True)
    return rows, total_a, total_b


def _texts(stories, attr: str, include_prompt: bool) -> list[str]:
    out = []
    for story in stories:
        text = getattr(story, attr)
        if include_prompt:
            text = (story.prompt + "\n\n" + text) if story.prompt else text
        out.append(text)
    return out


def pair_texts(corpus_a, corpus_b, include_prompt: bool):
    """Texts of two models restricted to the prompts both generated."""
    partner_by_id = {story.story_id: story for story in corpus_b.stories}
    paired = [s for s in corpus_a.stories if s.story_id in partner_by_id]
    texts_a = _texts(paired, "model_text", include_prompt)
    texts_b = _texts(
        [partner_by_id[s.story_id] for s in paired], "model_text", include_prompt
    )
    return texts_a, texts_b, len(paired)


def select_contrasts(
    corpora, *, against: str, pooled: bool, include_prompt: bool, all_pairs: bool = False
):
    """Return (label_a, label_b, texts_a, texts_b) contrasts.

    against="human": each model vs. its own human baseline. against=<model>:
    every other model vs. that model, on the prompts both generated.
    all_pairs=True: every model vs. its human baseline plus every model
    pair. pooled=True: one contrast of all generated stories vs. all
    unique human stories.
    """
    if pooled:
        human_texts, seen = [], set()
        for corpus in corpora:
            for story in corpus.stories:
                if story.story_id in seen:
                    continue
                seen.add(story.story_id)
                human_texts.append(story.human_text)
        model_texts = [
            story.model_text for corpus in corpora for story in corpus.stories
        ]
        return [("all-models", "human", model_texts, human_texts)]

    if all_pairs:
        contrasts = []
        for corpus in corpora:
            contrasts.append((
                corpus.model,
                "human",
                _texts(corpus.stories, "model_text", include_prompt),
                _texts(corpus.stories, "human_text", include_prompt),
            ))
        for i, corpus_a in enumerate(corpora):
            for corpus_b in corpora[i + 1:]:
                texts_a, texts_b, _ = pair_texts(corpus_a, corpus_b, include_prompt)
                contrasts.append((corpus_a.model, corpus_b.model, texts_a, texts_b))
        return contrasts

    if against == "human":
        return [
            (
                corpus.model,
                "human",
                _texts(corpus.stories, "model_text", include_prompt),
                _texts(corpus.stories, "human_text", include_prompt),
            )
            for corpus in corpora
        ]

    partner = next((c for c in corpora if c.model == against), None)
    if partner is None:
        available = ", ".join(c.model for c in corpora)
        raise SystemExit(
            f"--against {against!r} is not a loaded model. Loaded models: {available}."
        )
    contrasts = []
    for corpus in corpora:
        if corpus.model == against:
            continue
        texts_a, texts_b, _ = pair_texts(corpus, partner, include_prompt)
        contrasts.append((corpus.model, against, texts_a, texts_b))
    return contrasts


def run_keywords(args: argparse.Namespace) -> dict:
    """Run the configured contrasts and return the report structure."""
    if args.pooled and args.all_pairs:
        raise SystemExit("Choose either --pooled or --all-pairs, not both.")
    corpora = load_corpora(
        Path(args.data_root), args.models.split(",") if args.models else None
    )
    if not corpora:
        raise SystemExit(f"No model directories with stories found under {args.data_root}")

    options = dict(
        case_insensitive=not args.case_sensitive,
        lemmatize=args.lemmatize,
        strip_stopwords=args.strip_stopwords,
    )
    contrasts = select_contrasts(
        corpora, against=args.against, pooled=args.pooled,
        include_prompt=not args.skip_prompt, all_pairs=args.all_pairs,
    )

    results = {
        "config": {
            "models": [c.model for c in corpora],
            "against": args.against,
            "pooled": args.pooled,
            "top_k": args.top_k,
            "min_count": args.min_count,
            "smoothing": args.smoothing,
            "case_insensitive": not args.case_sensitive,
            "lemmatize": args.lemmatize,
            "strip_stopwords": args.strip_stopwords,
            "include_prompt": not args.skip_prompt,
        },
        "contrasts": [],
    }
    for label_a, label_b, texts_a, texts_b in contrasts:
        counter_a = group_counters(texts_a, **options)
        counter_b = group_counters(texts_b, **options)
        rows, total_a, total_b = keyword_scores(counter_a, counter_b, args.smoothing)
        ranked = [r for r in rows if r["count_a"] + r["count_b"] >= args.min_count]
        results["contrasts"].append({
            "group_a": label_a,
            "group_b": label_b,
            "n_texts_a": len(texts_a),
            "n_texts_b": len(texts_b),
            "n_tokens_a": total_a,
            "n_tokens_b": total_b,
            "characteristic_a": ranked[: args.top_k],
            "characteristic_b": list(reversed(ranked[-args.top_k:])),
        })
    return results


def row(entry: dict) -> str:
    relative = "inf" if entry["relative_freq"] is None else f"{entry['relative_freq']:.2f}"
    return (
        f"{entry['word']!r:18} "
        f"A={entry['count_a']:>5} ({entry['freq_a']:.4f})  "
        f"B={entry['count_b']:>5} ({entry['freq_b']:.4f})  "
        f"logOR={entry['log_odds']:>7.3f}  rel={relative}"
    )


def print_report(results: dict) -> None:
    config = results["config"]
    print(
        f"Keyword contrasts (top {config['top_k']}, min_count {config['min_count']}, "
        f"smoothing {config['smoothing']}, lemmatize={config['lemmatize']}, "
        f"strip_stopwords={config['strip_stopwords']})"
    )
    for contrast in results["contrasts"]:
        label_a, label_b = contrast["group_a"], contrast["group_b"]
        print(f"\n=== {label_a} vs {label_b} ===")
        print(
            f"  {contrast['group_a']}: {contrast['n_texts_a']} texts, "
            f"{contrast['n_tokens_a']:,} tokens | "
            f"{contrast['group_b']}: {contrast['n_texts_b']} texts, "
            f"{contrast['n_tokens_b']:,} tokens"
        )
        print(f"\n--- Top {config['top_k']} words characteristic of {label_a} ---")
        for entry in contrast["characteristic_a"]:
            print("  " + row(entry))
        print(f"\n--- Top {config['top_k']} words characteristic of {label_b} ---")
        for entry in contrast["characteristic_b"]:
            print("  " + row(entry))
