"""The shipped model, end to end, on sentences and chat messages written for these tests (not from any
corpus), and the teencode list against the shipped vocabulary."""

import json
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from themdau.restorer import load
from themdau.teencode import SHORTHAND, UNMARKED
from themdau.text import strip_diacritics, tokenize

MODELS = Path(__file__).resolve().parents[1] / "models"
SENTENCES = (Path(__file__).parent / "data" / "everyday.txt").read_text(encoding="utf-8").splitlines()

TEENCODE_FLOOR = 0.80  # the shipped model scores higher; see results/README.md

pytestmark = pytest.mark.skipif(not (MODELS / "themdau.onnx").exists(), reason="no trained model")


def test_everyday_sentences_are_mostly_right() -> None:
    restorer = load(MODELS)
    right = total = 0
    for sentence in SENTENCES:
        expected = [t.text for t in tokenize(sentence) if t.is_word]
        got = [w.restored for w in restorer.restore(strip_diacritics(sentence)).words]
        right += sum(a == b for a, b in zip(expected, got, strict=True))
        total += len(expected)
    assert right / total >= 0.93, f"{right}/{total} words right"


def test_context_decides_between_forms() -> None:
    restorer = load(MODELS)
    assert restorer.restore("Toi nam o nha ca nam nay").text == "Tôi nằm ở nhà cả năm nay"  # nằm, then năm


def test_teencode_messages_are_mostly_right() -> None:
    restorer = load(MODELS)
    rows = (Path(__file__).parent / "data" / "teencode.tsv").read_text(encoding="utf-8").splitlines()
    right = total = 0
    for typed, expected in (row.split("\t") for row in rows if row and not row.startswith("#")):
        want = [t.text for t in tokenize(expected) if t.is_word]
        got = [t.text for t in tokenize(restorer.restore(typed, teencode=True).text) if t.is_word]
        right += sum(b.size for b in SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks())
        total += len(want)
    assert right / total >= TEENCODE_FLOOR, f"{right}/{total} words right"


def test_every_rewrite_is_made_of_words_the_model_knows() -> None:
    inputs = set(json.loads((MODELS / "vocab.json").read_text(encoding="utf-8"))["inputs"][2:])
    words = [word for text in [*SHORTHAND.values(), *UNMARKED.values()] for word in text.split()]
    assert not [word for word in words if strip_diacritics(word) not in inputs]
