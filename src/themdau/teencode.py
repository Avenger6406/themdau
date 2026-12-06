"""Teencode and chat shorthand, rewritten as standard Vietnamese before the model adds marks.

People who type without marks often type in teencode too: "ko" for không, "dc" for được, "mk" for
mình, "ntn" for như thế nào, stretched letters for emphasis ("nhaaaa"), "w" for "qu" ("wa"). This
module rewrites such a word, and the model then chooses the marks of the result from context like for
any other word, so "wa" can still become "qua" or "quá".

It is deliberately conservative, because a wrong rewrite is worse than none: only known chat forms
are rewritten; shorthand that is also an ordinary word or abbreviation is left alone ("lun": lùn,
"khum": khum người, "hông": the hip, "dk": được or điều kiện, "bt": bình thường or bài tập); capitals
("DC", "MS") are acronyms; and train/evaluate.py counts how many words of ordinary text this changes.
"""

from __future__ import annotations

from collections.abc import Callable

from themdau.text import strip_diacritics

# Shorthand -> the standard words, spelled in full: the model does not change them.
SHORTHAND: dict[str, str] = {
    # không
    **dict.fromkeys(["ko", "kô", "k", "kh", "khg", "hok"], "không"),
    # được, gì, vậy, với, rồi, thôi
    **dict.fromkeys(["dc", "đc"], "được"),
    **dict.fromkeys(["j", "ji", "jì", "gj"], "gì"),
    **dict.fromkeys(["z", "zậy", "zay", "dzậy", "dzay", "zị", "dzị"], "vậy"),
    "vs": "với",
    **dict.fromkeys(["r", "rùi"], "rồi"),
    **dict.fromkeys(["thui", "thuj"], "thôi"),
    # people
    "ng": "người",
    "ngta": "người ta",
    **dict.fromkeys(["mn", "mng"], "mọi người"),
    "ny": "người yêu",
    **dict.fromkeys(["mk", "mik", "mjk", "mjnh"], "mình"),
    "cj": "chị",
    "vk": "vợ",
    "ck": "chồng",
    "ae": "anh em",
    # time
    **dict.fromkeys(["bh", "bjo", "bjờ", "bgio"], "bây giờ"),
    "hnay": "hôm nay",
    "hqua": "hôm qua",
    "hum": "hôm",
    "trc": "trước",
    "ms": "mới",
    **dict.fromkeys(["đag", "dag"], "đang"),
    "chx": "chưa",
    # everyday words
    **dict.fromkeys(["bik", "bjk", "bjt"], "biết"),
    "ntn": "như thế nào",
    "kcj": "không có gì",
    "lm": "làm",
    **dict.fromkeys(["cx", "cũg"], "cũng"),
    "nhìu": "nhiều",
    **dict.fromkeys(["qá", "qa", "wá"], "quá"),
    "iu": "yêu",
    "hc": "học",
    "ns": "nói",
    "mún": "muốn",
    **dict.fromkeys(["thik", "thjk"], "thích"),
    **dict.fromkeys(["nhg", "nhưg"], "nhưng"),
    **dict.fromkeys(["zui", "dzui"], "vui"),
    **dict.fromkeys(["zô", "dzô"], "vô"),
    "zào": "vào",
    "zề": "về",
    "zời": "trời",
    "camon": "cảm ơn",
    "cf": "cà phê",
    **dict.fromkeys(["đt", "dt"], "điện thoại"),
    "kq": "kết quả",
    "sv": "sinh viên",
    "gv": "giáo viên",
    # particles
    "oy": "ơi",
    "ak": "à",
    "uk": "ừ",
}

# Shorthand whose marks depend on the sentence: the model picks them ("wa": qua or quá).
UNMARKED: dict[str, str] = {"wa": "qua"}

# Letters teencode swaps in at the start of a word, and what standard spelling uses there.
_SWAPS = (("w", "qu"), ("f", "ph"), ("j", "gi"))
_VOWELS = frozenset("aeiouy")
_ROMAN = frozenset("ivxlcdm")

# What the vocabulary knows about an unmarked, lowercase syllable: its possible forms ([] if unknown).
Forms = Callable[[str], list[str]]


def _collapse(word: str) -> str:
    """Undo stretching: 'nhaaaa' -> 'nha', 'quáaaa' -> 'quá'. A vowel three times running is never
    Vietnamese, while twice can be ('xoong', 'lưu'); consonant runs ('www') and Roman numerals stay."""
    if set(word) <= _ROMAN:
        return word
    out: list[str] = []
    i = 0
    while i < len(word):
        first = word[i]
        base = strip_diacritics(first)
        same = {first, base}
        j = i + 1
        while j < len(word) and word[j] in same:
            j += 1
        out.append(first if j - i >= 3 and base in _VOWELS else word[i:j])
        i = j
    return "".join(out)


def _vietnamese(forms: list[str], plain: str) -> bool:
    """A Vietnamese syllable takes marks; a foreign word in the vocabulary has one form, itself."""
    return len(forms) > 1 or (len(forms) == 1 and forms[0] != plain)


def rewrite(word: str, forms: Forms) -> tuple[str, bool] | None:
    """The standard words a chat word stands for, and whether they are final; None to leave it as typed.

    Final means spelled in full from the shorthand list. Otherwise the model still chooses the marks
    of any unmarked syllable, so "wa" can become qua or quá. The caller copies a capital letter back.
    """
    if len(word) > 1 and word.isupper():  # DC, MS, SV: an acronym, not teencode
        return None
    if len(word) == 1 and not word.islower():  # "K" in "vitamin K"
        return None
    lower = word.lower()
    collapsed = _collapse(lower)
    if collapsed in SHORTHAND:
        return SHORTHAND[collapsed], True
    if collapsed in UNMARKED:
        return UNMARKED[collapsed], False
    if not forms(strip_diacritics(collapsed)):  # a word the model has never seen ("fan" it has)
        for teen, standard in _SWAPS:
            if collapsed.startswith(teen) and len(collapsed) > 1:
                swapped = standard + collapsed[len(teen) :]
                plain = strip_diacritics(swapped)
                if _vietnamese(forms(plain), plain):
                    return swapped, False
    return (collapsed, False) if collapsed != lower else None
