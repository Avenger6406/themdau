"""The model: a bidirectional LSTM over syllables that picks, for each one, among the forms it can take.

Each input syllable comes with its own short list of candidate forms ("ma": mà, mã, ma, mạ, má, mả).
The network reads the whole sentence both ways, turns each position into a vector, and scores every
candidate by a dot product with that candidate's own embedding. Impossible forms are masked out, so
the model can never write a syllable that is not a real form of what was typed.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

NEG = -1e4  # masked logit; finite so it survives export and half precision


class DiacriticTagger(nn.Module):
    def __init__(
        self,
        candidates: torch.Tensor,
        n_outputs: int,
        embedding: int = 128,
        hidden: int = 192,
        layers: int = 2,
        output: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        n_inputs = candidates.shape[0]
        self.embed = nn.Embedding(n_inputs, embedding, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding, hidden, num_layers=layers, bidirectional=True, batch_first=True, dropout=dropout
        )
        self.drop = nn.Dropout(dropout)
        self.project = nn.Linear(2 * hidden, output)
        self.out = nn.Embedding(n_outputs, output, padding_idx=0)
        self.out_bias = nn.Embedding(n_outputs, 1, padding_idx=0)
        self.register_buffer("candidates", candidates)  # [inputs, K] output ids, 0 = no candidate
        self.register_buffer("valid", candidates > 0)

    def encode(self, ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.drop(self.embed(ids))
        if lengths is None:  # inference: one unpadded sequence
            h, _ = self.lstm(x)
        else:  # training: padded batch; packing keeps padding out of the backward direction
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=ids.shape[1])
        return self.project(self.drop(h))  # [B, T, D]

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B, T, K] over each position's candidates."""
        h = self.encode(ids, lengths)
        cand = self.candidates[ids]  # [B, T, K]
        scores = torch.einsum("btd,btkd->btk", h, self.out(cand)) + self.out_bias(cand).squeeze(-1)
        return scores.masked_fill(~self.valid[ids], NEG)


class Exportable(nn.Module):
    """What ships: syllable ids in, a probability for each candidate out."""

    def __init__(self, model: DiacriticTagger) -> None:
        super().__init__()
        self.model = model

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(ids), dim=-1)
