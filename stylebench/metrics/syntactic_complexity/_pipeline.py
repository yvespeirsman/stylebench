"""Shared spaCy pipeline loading for the syntactic-complexity metrics."""

import spacy


def load_pipeline(language: str, exclude: list[str]):
    """Load the spaCy statistical model for `language`.

    Sentence segmentation and dependency parsing need a trained model
    (the blank pipeline has no parser), so this raises an informative
    error when the model wheel is not installed.
    """
    model = f"{language}_core_web_sm"
    try:
        return spacy.load(model, exclude=exclude)
    except OSError:
        raise RuntimeError(
            f"The spaCy model {model!r} is required for syntactic metrics. "
            f"Install it with: `.venv/bin/python -m spacy download {model}` "
            f"(or pip-install the matching model wheel; see scripts/requirements.txt)."
        ) from None
