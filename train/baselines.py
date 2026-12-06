"""Counting baselines the neural model has to beat.

- Most frequent form: each syllable gets the form seen most often in training, ignoring context.
- Bigram + Viterbi: the classic statistical approach. A bigram language model over accented
  syllables, smoothed with interpolated absolute discounting, and the Viterbi algorithm to find the
  most likely sequence of forms for the whole sentence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from prepare_data import encode

from themdau.restorer import Vocabulary

DISCOUNT = 0.75
# The network saw each everyday sentence about 20 times as often as each Wikipedia window (40 of every
# 256 examples in the second pass), so the counts weigh them the same way: same data, same mixture.
EVERYDAY_WEIGHT = 20


def training_data(data: Path, vocab: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    """What the network trained on, as encoded windows: Wikipedia, then the everyday sentences."""
    arrays = np.load(data / "train.npz")
    x, y = arrays["x"], arrays["y"]
    everyday = data / "everyday-train.txt"
    if everyday.exists():
        rows = [line.split() for line in everyday.read_text(encoding="utf-8").splitlines() if line.strip()]
        ex, ey = encode(rows, vocab)
        x = np.concatenate([x, np.tile(ex, (EVERYDAY_WEIGHT, 1))])
        y = np.concatenate([y, np.tile(ey, (EVERYDAY_WEIGHT, 1))])
    return x, y


class BigramScorer:
    def __init__(self, vocab: Vocabulary, x: np.ndarray, y: np.ndarray) -> None:
        sizes = np.array([max(1, len(f)) for f in vocab.forms], dtype=np.int64)
        self.offset = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.sizes = sizes
        self.size = int(sizes.sum())
        self.bos = self.size  # sentence start, as a context only
        self.base = self.size + 1

        ambiguous = sizes[x] > 1
        g = self.offset[x] + np.where(ambiguous, np.maximum(y, 0), 0)
        g = np.where(ambiguous & (y < 0), -1, g)  # form outside the candidates: unknown
        g = np.where(x == 0, -2, g)  # padding
        unigram = np.bincount(g[g >= 0], minlength=self.size).astype(np.float64)
        self.unigram = np.log((unigram + 1) / (unigram.sum() + self.size))

        previous = np.concatenate([np.full((len(g), 1), self.bos), g[:, :-1]], axis=1)
        keep = (g >= 0) & (previous >= 0)
        keys = previous[keep] * self.base + g[keep]
        self.keys, counts = np.unique(keys, return_counts=True)
        self.counts = counts.astype(np.float64)
        context = self.keys // self.base
        self.context_total = np.bincount(context, weights=self.counts, minlength=self.base)
        self.context_types = np.bincount(context, minlength=self.base).astype(np.float64)

    def export(self, path: Path, weight: float, min_count: int = 2) -> None:
        """The table the fused restorer serves (themdau.bigram.BigramLM): the same model, with pairs
        seen fewer than min_count times pruned to the unigram fallback."""
        keep = self.counts >= min_count
        keys = self.keys[keep]
        context = keys // self.base
        total = self.context_total[context]
        backoff = np.where(
            self.context_total > 0, DISCOUNT * self.context_types / np.maximum(self.context_total, 1), 1.0
        )
        np.savez_compressed(
            path,
            keys=keys.astype(np.uint32),
            discounted=(np.maximum(self.counts[keep] - DISCOUNT, 0) / total).astype(np.float16),
            backoff=backoff.astype(np.float32),
            unigram=np.exp(self.unigram).astype(np.float32),
            weight=np.float32(weight),
        )

    def _candidates(self, index: int) -> np.ndarray:
        return self.offset[index] + np.arange(self.sizes[index])

    def _transition(self, previous: np.ndarray, current: np.ndarray) -> np.ndarray:
        """log P(current | previous) for every pair, as a [len(previous), len(current)] matrix."""
        keys = previous[:, None] * self.base + current[None, :]
        where = np.searchsorted(self.keys, keys).clip(max=len(self.keys) - 1)
        count = np.where(self.keys[where] == keys, self.counts[where], 0.0)
        total = self.context_total[previous][:, None]
        types = self.context_types[previous][:, None]
        backoff = np.exp(self.unigram[current])[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(
                total > 0,
                np.maximum(count - DISCOUNT, 0) / total + DISCOUNT * types / np.maximum(total, 1) * backoff,
                backoff,
            )
        return np.log(np.maximum(p, 1e-12))

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        """Viterbi over the window; returns a one-hot score per position for the chosen form."""
        k = int(self.sizes.max())
        scores = np.zeros((len(ids), k))
        if len(ids) == 0:
            return scores
        states = [self._candidates(int(i)) for i in ids]
        delta = self._transition(np.array([self.bos]), states[0])[0]
        back: list[np.ndarray] = []
        for t in range(1, len(ids)):
            step = delta[:, None] + self._transition(states[t - 1], states[t])
            back.append(step.argmax(0))
            delta = step.max(0)
        best = int(delta.argmax())
        path = [best]
        for pointers in reversed(back):
            best = int(pointers[best])
            path.append(best)
        for t, choice in enumerate(reversed(path)):
            scores[t, choice] = 1.0
        return scores
