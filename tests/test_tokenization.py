"""Tests for the shared word tokenizer."""

from stylebench.tokenization import normalize_unicode, words


def test_keeps_internal_apostrophes_and_hyphens():
    assert words("Don't stop the short-term work") == [
        "don't", "stop", "the", "short-term", "work",
    ]


def test_discards_bare_fragments():
    # A fragment with no preceding word is dropped; one attached to a word
    # (even across spaces) is a possessive/contraction and stays joined.
    assert words("'s fine, 'twas night") == ["fine", "night"]
    assert words("the dog ' s bone") == ["the", "dog's", "bone"]


def test_joins_spaced_straight_apostrophe_contractions():
    assert words("don ' t stop, I ' ll go") == ["don't", "stop", "i'll", "go"]


def test_joins_spaced_curly_apostrophe_contractions():
    # Spaced curly apostrophes are a human-corpus artifact ("I ’ m").
    assert words("I \u2019 m here, she \u2019 d know") == ["i'm", "here", "she'd", "know"]


def test_joins_shouted_all_caps_contractions():
    assert words("SHIT I ' VE GOT WORK IN THE MORNING") == [
        "shit", "i've", "got", "work", "in", "the", "morning",
    ]


def test_folds_clock_abbreviations():
    assert words("At 2:13 a.m. and 11 p.m. sharp") == [
        "at", "2", "13", "am", "and", "11", "pm", "sharp",
    ]


def test_does_not_join_quote_like_apostrophes():
    # An apostrophe followed by a non-contraction word is quoting, not a
    # contraction, and must stay split.
    assert words("won ' the game") == ["won", "the", "game"]
    assert words("mod ' admin") == ["mod", "admin"]


def test_repeated_spaced_contractions():
    assert words("I ' m gon ' na go") == ["i'm", "gonna", "go"]


def test_curly_forms_are_normalized():
    assert normalize_unicode("\u2019\u201c\u201d\u2014") == "'\"\"-"
