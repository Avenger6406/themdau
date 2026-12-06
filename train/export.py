"""Export the trained model to ONNX, quantize it to int8, check both against PyTorch, and build the
bigram table the restorer fuses with it.

    python train/export.py

Writes models/themdau-fp32.onnx and models/themdau.onnx (int8, the one the API serves), copies the
vocabulary, and writes models/bigram.npz with the fusion weight chosen on the validation sets (never
on a test set). Serving then needs ONNX Runtime and NumPy only: no PyTorch in the container.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, str(Path(__file__).parent))

from baselines import BigramScorer, training_data
from model import DiacriticTagger, Exportable
from prepare_data import encode

from themdau.bigram import BigramLM, FusionScorer
from themdau.restorer import OnnxScorer, Vocabulary
from train import candidate_table, lines

FUSION_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)  # 0 is the network alone

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"


def export(model: DiacriticTagger, fp32: Path, int8: Path) -> None:
    """Write the fp32 ONNX graph and its int8 (dynamic quantization) twin."""
    wrapper = Exportable(model).eval()
    example = torch.tensor([[2, 3, 4, 5, 6]], dtype=torch.long)
    torch.onnx.export(
        wrapper,
        (example,),
        str(fp32),
        input_names=["ids"],
        output_names=["probabilities"],
        dynamic_axes={"ids": {1: "words"}, "probabilities": {1: "words"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)


def tune_fusion(int8: Path, vocab: dict[str, object]) -> dict[str, object]:
    """Write models/bigram.npz, with the weight that does best on the two validation sets."""
    table = MODELS / "bigram.npz"
    counts = BigramScorer(Vocabulary.load(DATA / "vocab.json"), *training_data(DATA, vocab))
    counts.export(table, weight=1.0)
    forms: list[list[str]] = vocab["forms"]  # type: ignore[assignment]
    lm = BigramLM(table, [len(f) for f in forms])
    network = OnnxScorer(int8, threads=1)
    cached: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    validation = (("wikipedia", DATA / "val.txt", 1000), ("everyday", DATA / "everyday-val.txt", None))
    for name, path, limit in validation:
        x, y = encode(lines(path)[:limit], vocab)
        cached[name] = []
        for row, target in zip(x, y, strict=True):
            n = int((row > 0).sum())
            ids = row[:n].astype(np.int64)
            cached[name].append((ids, network(ids), target[:n]))
    results: dict[float, dict[str, float]] = {}
    for weight in FUSION_WEIGHTS:
        fusion = FusionScorer(network, lm, weight)
        results[weight] = {}
        for name, items in cached.items():
            right = total = 0
            for ids, probabilities, target in items:
                choice = fusion.combine(ids, probabilities).argmax(-1)
                mask = target >= 0
                right += int((choice[mask] == target[mask]).sum())
                total += int(mask.sum())
            results[weight][name] = right / total
        print(f"fusion weight {weight}: {results[weight]}", flush=True)
    best = max(results, key=lambda w: sum(results[w].values()))
    counts.export(table, weight=best)
    return {
        "fusion_weight": best,
        "fusion_validation": {str(w): r for w, r in results.items()},
        "bigram_megabytes": round(table.stat().st_size / 1e6, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    args = parser.parse_args()
    vocab = json.loads((DATA / "vocab.json").read_text(encoding="utf-8"))
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    model = DiacriticTagger(
        candidate_table(vocab), int(vocab["outputs"]), embedding=config["embedding"], hidden=config["hidden"]
    )
    model.load_state_dict(saved["state"])
    model.eval()
    wrapper = Exportable(model).eval()

    MODELS.mkdir(exist_ok=True)
    fp32 = MODELS / "themdau-fp32.onnx"
    int8 = MODELS / "themdau.onnx"
    export(model, fp32, int8)
    shutil.copy(DATA / "vocab.json", MODELS / "vocab.json")
    # Parity on validation sentences: same choices as PyTorch?
    windows = [line.split() for line in (DATA / "val.txt").read_text(encoding="utf-8").splitlines()][:1000]
    x, _ = encode(windows, vocab)
    # One thread everywhere, as in serving; it also keeps the check from fighting a training run for cores.
    torch.set_num_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = {
        name: ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for name, path in (("fp32", fp32), ("int8", int8))
    }
    n_forms = np.array([len(forms) for forms in vocab["forms"]])
    max_diff = 0.0
    agree = {"fp32": 0, "int8": 0}
    total = 0  # syllables with more than one possible form: the only ones where a choice can differ
    with torch.no_grad():
        for row in x:
            ids = row[row > 0][None, :].astype(np.int64)
            choosing = n_forms[ids[0]] > 1
            reference = wrapper(torch.from_numpy(ids)).numpy()
            choice = reference[0].argmax(-1)[choosing]
            total += choice.size
            for name, session in sessions.items():
                out = session.run(None, {"ids": ids})[0]
                agree[name] += int((out[0].argmax(-1)[choosing] == choice).sum())
                if name == "fp32":
                    max_diff = max(max_diff, float(np.abs(out - reference).max()))
    report: dict[str, object] = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_accuracy": saved["val"],
        "validation_everyday_accuracy": saved.get("score", saved["val"]) * 2 - saved["val"],
        "fp32_megabytes": round(fp32.stat().st_size / 1e6, 2),
        "int8_megabytes": round(int8.stat().st_size / 1e6, 2),
        "fp32_max_probability_difference": max_diff,
        "fp32_same_choice": agree["fp32"] / total,
        "int8_same_choice": agree["int8"] / total,
    }
    assert max_diff < 1e-3, "ONNX fp32 drifted from PyTorch"
    report |= tune_fusion(int8, vocab)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "export.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
