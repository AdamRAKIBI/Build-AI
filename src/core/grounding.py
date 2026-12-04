# src/core/grounding.py
"""
Is an extracted entity name actually supported by the text it was extracted from?

The LLM sometimes names an entity that is not in the chunk at all ("Coordonnateur SPS" in a passage
about health services), or one it half-remembers. This is a cheap, language-agnostic test, independent
of the ontology: accent/case/punctuation-insensitive, tolerant of plurals and word endings.

  grounded  the whole name occurs in the text, OR at least `threshold` of its significant words do
            (a significant word: 4+ letters, or any word containing a digit; matched on its first 6
            letters, so "ouvrages métalliques" matches "ouvrage métallique").

A name with no significant word ("k", "SPS") cannot be judged and counts as grounded.
Caveat: when the chunk is in another language than the entity names (the extractor translates),
a correct name is not found in the text. Measure by language before enforcing anything.
"""

import re
import unicodedata

_STOP = {"dans", "pour", "avec", "sont", "entre", "leurs", "leur", "etre", "tous", "tout", "cette", "cela",
         "dont", "plus", "sans", "sous", "vers", "chez", "par", "des", "les", "aux", "that", "with", "from",
         "this", "their", "which"}
_STEM = 6


def fold(text) -> str:
    t = unicodedata.normalize("NFKD", str(text or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def significant_words(name) -> list:
    return [w for w in fold(name).split() if w not in _STOP and (len(w) >= 4 or any(c.isdigit() for c in w))]


def text_index(text):
    """Pre-compute once per chunk: (folded text with padding, set of word stems)."""
    f = fold(text)
    return f" {f} ", {w[:_STEM] for w in f.split()}


def grounding_share(name, index) -> float:
    """1.0 = fully supported, 0.0 = nothing of it appears. `index` comes from text_index()."""
    padded, stems = index
    f = fold(name)
    if not f or f" {f} " in padded:
        return 1.0
    words = significant_words(name)
    if not words:
        return 1.0
    return sum(w[:_STEM] in stems for w in words) / len(words)


def is_grounded(name, index, threshold: float = 0.7) -> bool:
    return grounding_share(name, index) >= threshold
