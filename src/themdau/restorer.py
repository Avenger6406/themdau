"""Put diacritics back into Vietnamese text.

The pipeline is the same whatever chooses the forms (the neural model through ONNX Runtime, or a
counting baseline): split the text into words and gaps, optionally rewrite chat shorthand ("ko" ->
"không", see teencode.py), look each word up without its marks, let the chooser pick a form for every
word in context, then copy the original letter case back. Gaps (spaces, digits, punctuation) and words
the vocabulary does not know pass through unchanged, and a word the user already typed with marks is
kept as typed.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from themdau.teencode import rewrite
from themdau.text import Token, has_diacritics, match_case, strip_diacritics, tokenize

# Scores [T, K] for one window of input ids [T]: a probability (or any score) per candidate form.
Scorer = Callable[[np.ndarray], np.ndarray]

_SENTENCE_END = re.compile(r"[.!?;:\n]")


@dataclass(frozen=True)
class Vocabulary:
    inputs: list[str]
    forms: list[list[str]]
    window: int
    index: dict[str, int] = field(repr=False)

    @classmethod
    def load(cls, path: Path) -> Vocabulary:
        data = json.loads(path.read_text(encoding="utf-8"))
        inputs: list[str] = data["inputs"]
        return cls(inputs, data["forms"], int(data["window"]), {w: i for i, w in enumerate(inputs)})

    def encode(self, plain_lower: str) -> int:
        return self.index.get(plain_lower, 1)  # 1 = unknown


@dataclass(frozen=True)
class Piece:
    """A word or a gap of the input, and what happened to it."""

    original: str
    restored: str
    is_word: bool
    confidence: (
        float | None
    )  # None: nothing was chosen (a gap, an unknown word, one possible form, typed with marks)
    alternatives: list[tuple[str, float]]
    teencode: bool = False  # chat shorthand, rewritten as standard words before the marks were chosen


@dataclass(frozen=True)
class Result:
    text: str
    pieces: list[Piece]

    @property
    def words(self) -> list[Piece]:
        return [p for p in self.pieces if p.is_word]


class Restorer:
    def __init__(self, vocab: Vocabulary, scorer: Scorer) -> None:
        self.vocab = vocab
        self.scorer = scorer

    def forms(self, plain_lower: str) -> list[str]:
        """The forms an unmarked syllable can take, most frequent first; [] if the model never saw it."""
        index = self.vocab.encode(plain_lower)
        return self.vocab.forms[index] if index > 1 else []

    def restore(self, text: str, teencode: bool = False) -> Result:
        tokens = tokenize(text)
        # What the model reads: each word, or the standard words a piece of teencode stands for.
        syllables: list[str] = []
        owners: list[int] = []  # the token each syllable came from
        final: list[bool] = []  # spelled in full by the shorthand list: context for the model, not a choice
        rewritten: set[int] = set()
        sentence_ends: list[int] = []
        # Capitals in mixed-case text are an acronym (AI, FPT, SV), not a word to put marks on.
        mixed_case = any(c.islower() for c in text)
        for n, token in enumerate(tokens):
            if not token.is_word:
                if _SENTENCE_END.search(token.text):
                    sentence_ends.append(len(syllables))
                continue
            words, fixed = [token.text], mixed_case and len(token.text) > 1 and token.text.isupper()
            if teencode and not fixed and not _looks_like_code(tokens, n):
                replacement = rewrite(token.text, self.forms)
                if replacement is not None:
                    rewritten.add(n)
                    words, fixed = replacement[0].split(), replacement[1]
                    if token.text[0].isupper():
                        words[0] = words[0][0].upper() + words[0][1:]
            syllables += words
            owners += [n] * len(words)
            final += [fixed] * len(words)

        ids = np.array([self.vocab.encode(strip_diacritics(w).lower()) for w in syllables], dtype=np.int64)
        chosen: list[Piece] = []
        for start, end in self._windows(len(syllables), sentence_ends):
            scores = self.scorer(ids[start:end])
            chosen += [
                Piece(syllables[t], syllables[t], True, None, [])
                if final[t]
                else self._choose(syllables[t], int(ids[t]), scores[t - start])
                for t in range(start, end)
            ]
        by_token: dict[int, list[Piece]] = defaultdict(list)
        for n, piece in zip(owners, chosen, strict=True):
            by_token[n].append(piece)

        pieces: list[Piece] = []
        for n, token in enumerate(tokens):
            if not token.is_word:
                pieces.append(Piece(token.text, token.text, False, None, []))
            elif n in rewritten:
                parts = by_token[n]
                sure = [p.confidence for p in parts if p.confidence is not None]
                pieces.append(
                    Piece(
                        token.text,
                        " ".join(p.restored for p in parts),
                        True,
                        min(sure) if sure else None,
                        parts[0].alternatives if len(parts) == 1 else [],
                        teencode=True,
                    )
                )
            else:
                pieces.append(by_token[n][0])
        return Result("".join(p.restored for p in pieces), pieces)

    def _windows(self, count: int, sentence_ends: Sequence[int]) -> list[tuple[int, int]]:
        """Syllable ranges to score together: sentences, cut to the window length the model was trained on."""
        spans: list[tuple[int, int]] = []
        start = 0
        for cut in [*sorted(set(sentence_ends)), count]:
            while cut - start > self.vocab.window:
                spans.append((start, start + self.vocab.window))
                start += self.vocab.window
            if cut > start:
                spans.append((start, cut))
                start = cut
        return spans

    def _choose(self, word: str, index: int, scores: np.ndarray) -> Piece:
        forms = self.vocab.forms[index] if index > 1 else []
        if not forms or has_diacritics(word):
            return Piece(word, word, True, None, [])
        if len(forms) == 1:
            return Piece(word, match_case(word, forms[0]), True, None, [])
        probabilities = np.asarray(scores[: len(forms)], dtype=np.float64)
        probabilities = probabilities / max(float(probabilities.sum()), 1e-12)
        ranked = np.argsort(-probabilities)
        best = int(ranked[0])
        alternatives = [
            (match_case(word, forms[int(k)]), round(float(probabilities[k]), 4)) for k in ranked[:4]
        ]
        restored = match_case(word, forms[best])
        return Piece(word, restored, True, round(float(probabilities[best]), 4), alternatives)


def _looks_like_code(tokens: Sequence[Token], n: int) -> bool:
    """Not teencode: '5k' (five thousand), '3h', and initials such as 'j c d' (one letter beside another)."""
    before = tokens[n - 1].text if n > 0 else ""
    after = tokens[n + 1].text if n + 1 < len(tokens) else ""
    if before[-1:].isdigit() or after[:1].isdigit():
        return True
    if len(tokens[n].text) == 1:
        neighbours = [tokens[m].text for m in (n - 2, n + 2) if 0 <= m < len(tokens) and tokens[m].is_word]
        return any(len(word) == 1 for word in neighbours)
    return False


class OnnxScorer:
    """The trained model, run by ONNX Runtime on the CPU (no PyTorch needed to serve)."""

    def __init__(self, model_path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        probabilities = self.session.run(None, {self.input: ids.astype(np.int64)[None, :]})[0]
        return np.asarray(probabilities[0])


def most_frequent_scorer(vocab: Vocabulary) -> Scorer:
    """Baseline: always the form seen most often in training (forms are stored most frequent first)."""

    def score(ids: np.ndarray) -> np.ndarray:
        k = max((len(f) for f in vocab.forms), default=1)
        scores = np.zeros((len(ids), k))
        scores[:, 0] = 1.0
        return scores

    return score


def load(models: Path, threads: int = 1) -> Restorer:
    """The shipped restorer: the int8 network, fused with the bigram model when its table is there."""
    from themdau.bigram import BigramLM, FusionScorer

    vocab = Vocabulary.load(models / "vocab.json")
    network = OnnxScorer(models / "themdau.onnx", threads)
    table = models / "bigram.npz"
    if not table.exists():
        return Restorer(vocab, network)
    return Restorer(vocab, FusionScorer(network, BigramLM(table, [len(f) for f in vocab.forms])))
