"""Draw the two README charts from the results files.

    python train/charts.py      # after train.py and evaluate.py

results/learning.png  validation accuracy during training, against the bigram baseline
results/accuracy.png  word accuracy of each method on the three test sets
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from baselines import BigramScorer, training_data
from evaluate import SHIPPED
from prepare_data import encode

from themdau.restorer import Vocabulary

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
INK, INK_2, INK_3, RULE = "#16191f", "#4d5563", "#7b8392", "#d8dce3"
GREY, ACCENT, ACCENT_SOFT, ACCENT_2 = "#a3a9b3", "#d42a1f", "#e8928b", "#2f6db5"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_3,
        "ytick.color": INK_3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    }
)


def bigram_accuracy(scorer: BigramScorer, path: Path, vocab_json: dict[str, object]) -> float:
    """The bigram baseline on a validation file, measured like train.py measures the network."""
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    x, y = encode(rows, vocab_json)
    right = total = 0
    for row, target in zip(x, y, strict=True):
        n = int((row > 0).sum())
        choice = scorer(row[:n]).argmax(-1)
        mask = target[:n] >= 0
        right += int((choice[mask] == target[:n][mask]).sum())
        total += int(mask.sum())
    return right / total


def learning_curve() -> None:
    vocab_json = json.loads((DATA / "vocab.json").read_text(encoding="utf-8"))
    scorer = BigramScorer(Vocabulary.load(DATA / "vocab.json"), *training_data(DATA, vocab_json))
    log = [json.loads(line) for line in (ROOT / "checkpoints" / "log.jsonl").read_text().splitlines()]
    seen = np.array([r["windows_seen"] for r in log]) / 1000
    wiki = np.array([r["val_ambiguous_accuracy"] for r in log]) * 100
    mixed = [i for i, r in enumerate(log) if "val_everyday_accuracy" in r]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    curves = [("Wikipedia", wiki, seen, ACCENT, DATA / "val.txt")]
    if mixed:
        everyday = np.array([log[i]["val_everyday_accuracy"] for i in mixed]) * 100
        curves.append(("Everyday sentences", everyday, seen[mixed], ACCENT_2, DATA / "everyday-val.txt"))
        restart = (seen[mixed[0] - 1] + seen[mixed[0]]) / 2 if mixed[0] > 0 else seen[0]
        ax.axvline(restart, color=RULE, linewidth=1)
        ax.text(restart, 99.5, " second pass: everyday sentences mixed in", color=INK_3, va="top", fontsize=9)
    for name, values, xs, color, val_file in curves:
        baseline = bigram_accuracy(scorer, val_file, vocab_json) * 100
        ax.axhline(baseline, color=color, linewidth=1, linestyle=(0, (4, 3)), alpha=0.6)
        label = f"bigram baseline, {name.lower()}: {baseline:.1f} %"
        ax.text(seen[0], baseline + 0.4, label, color=color, fontsize=9)
        ax.plot(xs, values, color=color, linewidth=2, marker="o", markersize=3.5, label=name)
        ax.annotate(
            f"{values[-1]:.1f} %",
            (xs[-1], values[-1]),
            textcoords="offset points",
            xytext=(6, -3),
            color=color,
            fontweight="bold",
        )
    ax.set_xlabel("Training examples seen (thousands)")
    ax.set_ylabel("Validation accuracy (%)")
    low = min(float(values.min()) for _, values, *_ in curves)
    ax.set_ylim(min(low, 80.0) - 2, 100)
    ax.grid(axis="y", color=RULE, linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Validation accuracy while training", x=0.02, ha="left", color=INK, fontsize=13, fontweight="bold"
    )
    ax.set_title(
        "Syllables that need a choice, on held-out text; dashed: the bigram baseline on the same text",
        loc="left",
        color=INK_2,
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "learning.png")


def accuracy_chart() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    methods = ["Most frequent form", "Bigram + Viterbi", "BiLSTM, ONNX int8", SHIPPED]
    labels = ["Most frequent form", "Bigram + Viterbi", "BiLSTM alone", "ThêmDấu: BiLSTM + bigram"]
    tests = [
        ("test-news", "News, with case and punctuation"),
        ("test-everyday", "Everyday sentences"),
        ("test-wiki", "Held-out Wikipedia"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True)
    for ax, (test, title) in zip(axes, tests, strict=True):
        values = [metrics[test][m]["word_accuracy"] * 100 for m in methods]
        bars = ax.barh(labels, values, color=[GREY, GREY, ACCENT_SOFT, ACCENT], height=0.6)
        for bar, value in zip(bars, values, strict=True):
            y = bar.get_y() + bar.get_height() / 2
            label = f"{value:.1f} %"
            ax.text(value - 1.5, y, label, va="center", ha="right", color="white", fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left", color=INK_2, fontsize=10)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    fig.suptitle(
        "Words restored exactly right, on text none of the methods trained on",
        x=0.02,
        ha="left",
        color=INK,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy.png")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    learning_curve()
    accuracy_chart()
    print("wrote results/learning.png and results/accuracy.png")
