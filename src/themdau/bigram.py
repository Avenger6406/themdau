"""A bigram language model over accented forms, fused with the network at serving time.

The BiLSTM reads the whole sentence but learned from a few passes over the data on two CPU cores;
a bigram model has counted every pair of neighbouring forms in the same text. They make different
mistakes, so the restorer can combine them (shallow fusion, as in speech recognition):

    score(forms) = sum_t log p_network(form_t | sentence) + weight * sum_t log P_bigram(form_t | form_t-1)

and forward-backward gives, for every word, the probability of each form under that combined score.
The answer is the most probable form of each word, which is what maximizes the expected number of
words right, and the probabilities still drive the page's "unsure" underlines.

The table ships pruned to pairs seen at least twice (models/bigram.npz, written by train/export.py);
pruned pairs fall back to the unigram, like the smoothing does for unseen pairs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

Scorer = Callable[[np.ndarray], np.ndarray]


class BigramLM:
    """P(form | previous form) with interpolated absolute discounting, from a precomputed table."""

    def __init__(self, path: Path, forms_per_input: list[int]) -> None:
        table = np.load(path)
        self.keys = table["keys"]  # previous * base + current, sorted
        self.discounted = table["discounted"].astype(np.float64)  # max(count - D, 0) / total(previous)
        self.backoff = table["backoff"].astype(np.float64)  # D * types(previous) / total(previous), or 1
        self.unigram = table["unigram"].astype(np.float64)  # P(form)
        self.weight = float(table["weight"])
        sizes = np.maximum(1, np.asarray(forms_per_input, dtype=np.int64))
        self.offset = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.sizes = sizes
        self.bos = int(sizes.sum())  # the start of a sentence, as a context
        self.base = self.bos + 1

    def candidates(self, index: int) -> np.ndarray:
        """Global ids of the forms an input syllable can take (in the vocabulary's order)."""
        return np.asarray(self.offset[index] + np.arange(self.sizes[index]))

    def log_transition(self, previous: np.ndarray, current: np.ndarray) -> np.ndarray:
        """log P(current | previous) for every pair, as a [len(previous), len(current)] matrix."""
        keys = previous[:, None] * self.base + current[None, :]
        where = np.searchsorted(self.keys, keys).clip(max=len(self.keys) - 1)
        seen = np.where(self.keys[where] == keys, self.discounted[where], 0.0)
        p = seen + self.backoff[previous][:, None] * self.unigram[current][None, :]
        return np.asarray(np.log(np.maximum(p, 1e-12)))


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    top = x.max(axis=axis, keepdims=True)
    return np.asarray(np.squeeze(top, axis=axis) + np.log(np.exp(x - top).sum(axis=axis)))


class FusionScorer:
    """The network's probabilities and the bigram model together: per-word marginals [T, K]."""

    def __init__(self, network: Scorer, lm: BigramLM, weight: float | None = None) -> None:
        self.network = network
        self.lm = lm
        self.weight = lm.weight if weight is None else weight

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        return self.combine(ids, self.network(ids))

    def combine(self, ids: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        """Forward-backward over the fused score, from the network's probabilities for these ids."""
        out = np.zeros_like(probabilities, dtype=np.float64)
        if len(ids) == 0:
            return out
        states = [self.lm.candidates(int(i)) for i in ids]
        emit = [np.log(np.maximum(probabilities[t, : len(s)], 1e-9)) for t, s in enumerate(states)]
        move = [self.weight * self.lm.log_transition(np.array([self.lm.bos]), states[0])[0]]
        move += [self.weight * self.lm.log_transition(states[t - 1], states[t]) for t in range(1, len(ids))]
        forward = [emit[0] + move[0]]
        for t in range(1, len(ids)):
            forward.append(emit[t] + _logsumexp(forward[-1][:, None] + move[t], axis=0))
        backward = [np.zeros(len(states[-1]))]
        for t in range(len(ids) - 2, -1, -1):
            nxt = move[t + 1] + (emit[t + 1] + backward[0])[None, :]
            backward.insert(0, _logsumexp(nxt, axis=1))
        for t in range(len(ids)):
            joint = forward[t] + backward[t]
            joint = np.exp(joint - joint.max())
            out[t, : len(joint)] = joint / joint.sum()
        return out
