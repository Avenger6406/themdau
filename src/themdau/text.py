"""Vietnamese text utilities: removing and restoring diacritics, splitting text into syllables.

Vietnamese writes one syllable per space-separated word. Every syllable is a base form in plain
Latin letters plus marks: a vowel modification (ă â ê ô ơ ư đ) and at most one tone (á à ả ã ạ).
Removing the marks is deterministic; putting them back is the hard, ambiguous part:
"ma" can be ma, má, mà, mả, mã or mạ, and only the context decides.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Every lowercase letter that can appear in Vietnamese, with its base letter.
_VIETNAMESE = "aáàảãạăắằẳẵặâấầẩẫậeéèẻẽẹêếềểễệiíìỉĩịoóòỏõọôốồổỗộơớờởỡợuúùủũụưứừửữựyýỳỷỹỵdđ"
_BASE = {c: unicodedata.normalize("NFD", c)[0] for c in _VIETNAMESE}
_BASE["đ"] = "d"
_STRIP_TABLE = str.maketrans({**_BASE, **{c.upper(): b.upper() for c, b in _BASE.items()}})

LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz") | frozenset(_VIETNAMESE)

# A word is a run of letters; everything else (spaces, digits, punctuation) passes through untouched.
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def strip_diacritics(text: str) -> str:
    """'Tiếng Việt' -> 'Tieng Viet'. Works on any text; only Vietnamese marks are removed."""
    text = unicodedata.normalize("NFC", text)
    return text.translate(_STRIP_TABLE)


def has_diacritics(word: str) -> bool:
    return strip_diacritics(word) != word


def is_vietnamese_word(word: str) -> bool:
    return all(c in LETTERS for c in word.lower())


def match_case(source: str, target: str) -> str:
    """Copy the letter case of `source` onto `target` (same length): 'HA', 'hà' -> 'HÀ'."""
    if source.islower():
        return target
    if source.isupper() and len(source) > 1:
        return target.upper()
    return "".join(t.upper() if s.isupper() else t for s, t in zip(source, target, strict=True))


@dataclass(frozen=True)
class Token:
    """A piece of the input. Words get diacritics; everything else is copied as it is."""

    text: str
    start: int
    is_word: bool


def tokenize(text: str) -> list[Token]:
    """Split text into words and the gaps between them, keeping every character."""
    text = unicodedata.normalize("NFC", text)
    tokens: list[Token] = []
    position = 0
    for match in _WORD.finditer(text):
        if match.start() > position:
            tokens.append(Token(text[position : match.start()], position, False))
        tokens.append(Token(match.group(), match.start(), True))
        position = match.end()
    if position < len(text):
        tokens.append(Token(text[position:], position, False))
    return tokens
