"""When two texts are the same question for grading: differences only in how it is written.

Used by the pair packs to decide that two sentences share a group (see SPEC.md, "pairs").
It folds what never changes meaning: unicode form, case, spacing, curly apostrophes, trailing
sentence punctuation, and common English contractions ("what's" = "what is", "don't" =
"do not"). It keeps every word and all inner punctuation, so "how" vs "why", swapped words
and "not" still count as different questions.

This is the grader's rule, not a cache's. It is at least as loose as the exact adapter's
normalising, so an exact-match reuse is never graded wrong for a cosmetic difference.
"""

from __future__ import annotations

import re
import unicodedata

_APOSTROPHES = re.compile(r"[‘’ʼ`´]")
_SPACE = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?!.,;:…。？！]+$")

# Whole-word contractions whose stem changes ("won't" is not "wo not").
_IRREGULAR = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"\blet's\b"), "let us"),
]
_NOT = re.compile(r"\b(\w+)n't\b")
# "'s" is also a possessive ("John's car"), so expand it only after words where it means "is".
_IS = re.compile(r"\b(what|where|who|how|when|why|it|that|there|here|he|she|this)'s\b")
_REGULAR = [
    (re.compile(r"\b(\w+)'re\b"), r"\1 are"),
    (re.compile(r"\b(\w+)'ve\b"), r"\1 have"),
    (re.compile(r"\b(\w+)'ll\b"), r"\1 will"),
    (re.compile(r"\b(\w+)'m\b"), r"\1 am"),
    (re.compile(r"\b(\w+)'d\b"), r"\1 would"),
]


def expand_contractions(text: str) -> str:
    """Write common contractions out in full. Expects lowercase text with plain apostrophes."""
    for pattern, full in _IRREGULAR:
        text = pattern.sub(full, text)
    text = _NOT.sub(r"\1 not", text)
    text = _IS.sub(r"\1 is", text)
    for pattern, full in _REGULAR:
        text = pattern.sub(full, text)
    return text


def same_question_key(text: str) -> str:
    """Return a key that is equal for two texts exactly when they are the same question.

    "'s" after "who", "it" and so on can also mean "has", and "'d" can mean "had"; both sides
    of a comparison get the same reading, so this only misses when one side writes "has" or
    "had" out in full. It never joins two texts that differ in a real word.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _APOSTROPHES.sub("'", text)
    text = expand_contractions(text)
    text = _SPACE.sub(" ", text).strip()
    return _TRAILING.sub("", text) or text  # keep "???" distinct from an empty question
