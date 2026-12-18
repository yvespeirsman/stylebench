"""Shared word tokenization for stylebench metrics.

Tokenizes text into words, treating internal apostrophes and hyphens as part
of the same word (e.g. "don't", "short-term") while discarding bare
contraction fragments like "'s" or "'t". Spaced contractions are joined
first ("don ' t" and "I ’ m" -> "don't", "I'm"), matching the
tokenization used by `scripts/compare_word_frequencies.py`.
"""

import re

# Captures words with internal apostrophes/hyphens (e.g. don't, short-term,
# wouldn't've) while ignoring bare fragments like 's, 't, 'll.
_WORD_RE = re.compile(r"(?<![A-Za-z0-9'])[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")

# Join contractions written with spaces around the apostrophe, a common
# artifact of the human corpus ("I ’ m", "don ' t", and the shouted
# "I ' VE"). Only an apostrophe followed by a known contraction suffix is
# joined, so quotes such as "won ' the" stay separate words.
_SPACED_CONTRACTION_RE = re.compile(
    r"([A-Za-z])\s*['\u2019\u2018\u02bc\u0060]\s*(re|ve|ll|em|m|s|t|d)\b",
    re.IGNORECASE,
)

# Clock abbreviations ("2 a.m.") tokenize as "a" + "m" otherwise; models use
# them far more often than the human stories do.
_ABBREV_RE = re.compile(r"\b([ap])\.m\.(?!\w)", re.IGNORECASE)

# Merge informal contractions written as two words, another corpus artifact
# ("gon na" -> "gonna").
_MERGED_PAIRS = {
    ("gon", "na"): "gonna",
    ("wan", "na"): "wanna",
    ("lem", "me"): "lemme",
    ("gim", "me"): "gimme",
    ("got", "ta"): "gotta",
    ("kind", "a"): "kinda",
    ("sort", "a"): "sorta",
    ("lots", "a"): "lotsa",
    ("lot", "ta"): "lotta",
}

# Convert curly quotes and dashes to their ASCII equivalents.
_UNICODE_PUNCT = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2014": "-",
    "\u2013": "-",
    "\u2026": "...",
})


def normalize_unicode(text: str) -> str:
    """Convert curly quotes and dashes to ASCII so they tokenize cleanly."""
    return text.translate(_UNICODE_PUNCT)


def _pre_normalize(text: str) -> str:
    """Join spaced contractions and fold clock abbreviations."""
    prev = None
    while prev != text:
        prev = text
        text = _SPACED_CONTRACTION_RE.sub(r"\1'\2", text)
    return _ABBREV_RE.sub(r"\1m", text)


def _merge_informal_contractions(tokens: list[str]) -> list[str]:
    """Join adjacent pairs such as "gon na" -> "gonna" (corpus artifact)."""
    if not tokens:
        return tokens
    merged = [tokens[0]]
    for token in tokens[1:]:
        pair = (merged[-1].lower(), token.lower())
        if pair in _MERGED_PAIRS:
            merged[-1] = _MERGED_PAIRS[pair]
        else:
            merged.append(token)
    return merged


def words(
    text: str,
    *,
    lowercase: bool = True,
    normalize: bool = True,
) -> list[str]:
    """Return the list of word tokens in `text`.

    Args:
        text: The text to tokenize.
        lowercase: Lower-case every token (wordfreq lists are lower-case).
        normalize: Convert curly quotes and dashes to ASCII first.
    """
    if normalize:
        text = normalize_unicode(text)
    text = _pre_normalize(text)
    tokens = _WORD_RE.findall(text)
    tokens = _merge_informal_contractions(tokens)
    if lowercase:
        tokens = [t.lower() for t in tokens]
    return tokens
