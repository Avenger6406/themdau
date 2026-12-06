"""Training and export code paths, on a toy corpus, in seconds (CI installs CPU PyTorch for this)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).parent))

from export import export  # noqa: E402
from model import DiacriticTagger  # noqa: E402
from prepare_data import build_vocab, encode  # noqa: E402

from themdau.restorer import OnnxScorer, Restorer, Vocabulary  # noqa: E402
from train import candidate_table  # noqa: E402

SENTENCES = (Path(__file__).parents[1] / "tests" / "data" / "everyday.txt").read_text(encoding="utf-8")


def windows() -> list[list[str]]:
    words = [w.strip(".,?!").lower() for w in SENTENCES.split()]
    return [words[i : i + 12] for i in range(0, len(words), 12)] * 20


def test_a_toy_model_learns_exports_and_serves(tmp_path: Path) -> None:
    torch.manual_seed(0)
    data = windows()
    vocab = build_vocab(data)
    x, y = encode(data, vocab)
    model = DiacriticTagger(candidate_table(vocab), int(vocab["outputs"]), embedding=16, hidden=16, output=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    xb, yb = torch.from_numpy(x).long(), torch.from_numpy(y).long()
    lengths = (xb > 0).sum(1).clamp(min=1)
    losses = []
    for _ in range(30):
        logits = model(xb, lengths)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=-100
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 2, losses

    model.eval()
    fp32, int8 = tmp_path / "fp32.onnx", tmp_path / "int8.onnx"
    export(model, fp32, int8)
    ids = x[0][x[0] > 0][None, :].astype(np.int64)
    with torch.no_grad():
        reference = torch.softmax(model(torch.from_numpy(ids)), -1).numpy()
    session = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    assert np.abs(session.run(None, {"ids": ids})[0] - reference).max() < 1e-4

    inputs: list[str] = vocab["inputs"]  # type: ignore[assignment]
    restorer = Restorer(
        Vocabulary(inputs, vocab["forms"], 48, {w: i for i, w in enumerate(inputs)}),  # type: ignore[arg-type]
        OnnxScorer(int8),
    )
    assert restorer.restore("Toi dang hoc nam ba o truong dai hoc").text.startswith("Tôi")
