"""Text normalisation applied to both references and model output before scoring."""
from __future__ import annotations

import re
import unicodedata

# Legacy cedilla letters look like the correct comma-below ones but are different code points.
_CEDILLA = str.maketrans("şţŞŢ", "șțȘȚ")
_DIGIT_GROUP = re.compile(r"(?<=\d)[.\s](?=\d{3}(?!\d))")


def normalize(text: str) -> list[str]:
    """Lowercase words without punctuation.

    Hyphens split words ("s-a" -> "s a"), so a model is not punished for writing "s- a".
    Thousands separators are removed ("10.000" and "10 000" -> "10000").
    """
    text = unicodedata.normalize("NFC", text).translate(_CEDILLA).lower()
    text = _DIGIT_GROUP.sub("", text)
    return "".join(c if c.isalnum() else " " for c in text).split()


def strip_diacritics(words: list[str]) -> list[str]:
    """ă/â -> a, î -> i, ș -> s, ț -> t. Used to see how many errors are only missing diacritics."""
    decomposed = (unicodedata.normalize("NFD", w) for w in words)
    return ["".join(c for c in w if not unicodedata.combining(c)) for w in decomposed]
