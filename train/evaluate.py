"""Score every method on the two test sets and write results/metrics.json and results/README.md.

    python train/evaluate.py                 # baselines + the shipped ONNX models
    python train/evaluate.py --torch         # also the PyTorch checkpoint (needs torch)

Test sets (never seen in training):
- test-wiki: 10,000 passages from a different part of Wikipedia than the training text,
  lowercase without punctuation, like the training data.
- test-news: 3,323 news and story sentences from UD Vietnamese-VTB, with capitals and punctuation,
  closer to what people type.
- test-everyday: 500 held-out Common Voice sentences, everyday and spoken Vietnamese.
Every method goes through the same Restorer pipeline that serves the API, so what is measured is
what users get.

Teencode, for the shipped model: tests/data/teencode.tsv (47 chat messages written by hand) with the
rewriting on and off, and how many words of the ordinary test text the rewriting touches (each one is
a word it should have left alone).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from baselines import BigramScorer, training_data

from themdau.bigram import BigramLM, FusionScorer
from themdau.restorer import OnnxScorer, Restorer, Scorer, Vocabulary, most_frequent_scorer
from themdau.text import strip_diacritics, tokenize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
UNSURE_BELOW = 0.85  # also in models/model.json, which the page reads


def score(restorer: Restorer, lines: list[str], vocab: Vocabulary) -> dict[str, object]:
    words = right = ambiguous = ambiguous_right = sentences = sentences_right = 0
    flagged = flagged_wrong = confident = confident_right = 0
    confusions: Counter[tuple[str, str]] = Counter()
    seconds = 0.0
    for line in lines:
        reference = [t.text for t in tokenize(line) if t.is_word]
        started = time.perf_counter()
        output = restorer.restore(strip_diacritics(line)).words
        seconds += time.perf_counter() - started
        all_right = True
        for ref, piece in zip(reference, output, strict=True):
            words += 1
            plain = strip_diacritics(ref).lower()
            needs_choice = len(vocab.forms[vocab.encode(plain)]) > 1 if vocab.encode(plain) > 1 else False
            ok = ref == piece.restored
            right += ok
            if needs_choice:
                ambiguous += 1
                ambiguous_right += ok
            if piece.confidence is not None:
                if piece.confidence < UNSURE_BELOW:
                    flagged += 1
                    flagged_wrong += not ok
                else:
                    confident += 1
                    confident_right += ok
            if not ok:
                all_right = False
                confusions[(ref.lower(), piece.restored.lower())] += 1
        sentences += 1
        sentences_right += all_right
    wrong = words - right
    return {
        "word_accuracy": right / words,
        "ambiguous_accuracy": ambiguous_right / max(1, ambiguous),
        "sentence_accuracy": sentences_right / sentences,
        "words": words,
        "ambiguous_words": ambiguous,
        # The page underlines words chosen with less than UNSURE_BELOW probability.
        "flagged_share": flagged / words,
        "errors_flagged": flagged_wrong / max(1, wrong),
        "confident_accuracy": confident_right / max(1, confident),
        "words_per_second": words / seconds,
        "top_errors": [[ref, out, n] for (ref, out), n in confusions.most_common(12)],
    }


def chat(restorer: Restorer, pairs: list[tuple[str, str]], teencode: bool) -> dict[str, float]:
    """Words of the expected text found, in order, in the output (a rewrite can change the word count)."""
    right = total = exact = 0
    for typed, expected in pairs:
        want = [t.text for t in tokenize(expected) if t.is_word]
        got = [t.text for t in tokenize(restorer.restore(typed, teencode=teencode).text) if t.is_word]
        right += sum(
            block.size for block in SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks()
        )
        total += len(want)
        exact += want == got
    return {"word_accuracy": right / total, "sentence_accuracy": exact / len(pairs), "words": total}


def rewrites(restorer: Restorer, lines: list[str]) -> dict[str, object]:
    """How often teencode rewriting fires on ordinary text, where every rewrite is a mistake."""
    words = touched = 0
    seen: Counter[str] = Counter()
    for line in lines:
        for piece in restorer.restore(strip_diacritics(line), teencode=True).words:
            words += 1
            if piece.teencode:
                touched += 1
                seen[piece.original.lower()] += 1
    return {"words": words, "rewritten": touched, "most_common": seen.most_common(8)}


def torch_scorer(checkpoint: Path, vocab_json: dict[str, object]) -> Scorer:
    import torch
    from model import DiacriticTagger

    from train import candidate_table

    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    model = DiacriticTagger(
        candidate_table(vocab_json),
        int(vocab_json["outputs"]),
        embedding=config["embedding"],
        hidden=config["hidden"],
    )
    model.load_state_dict(saved["state"])
    model.eval()

    @torch.no_grad()
    def run(ids: np.ndarray) -> np.ndarray:
        return torch.softmax(model(torch.from_numpy(ids).long()[None, :]), -1)[0].numpy()

    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", action="store_true", help="also score the PyTorch checkpoint")
    parser.add_argument("--limit", type=int, default=0, help="score only the first N lines of each set")
    args = parser.parse_args()

    vocab = Vocabulary.load(MODELS / "vocab.json")
    vocab_json = json.loads((MODELS / "vocab.json").read_text(encoding="utf-8"))
    x, y = training_data(DATA, vocab_json)
    methods: dict[str, Scorer] = {
        "Most frequent form": most_frequent_scorer(vocab),
        "Bigram + Viterbi": BigramScorer(vocab, x, y),
    }
    if args.torch:
        methods["BiLSTM, PyTorch"] = torch_scorer(ROOT / "checkpoints" / "best.pt", vocab_json)
    for name, file in (("BiLSTM, ONNX", "themdau-fp32.onnx"), ("BiLSTM, ONNX int8", "themdau.onnx")):
        if (MODELS / file).exists():
            methods[name] = OnnxScorer(MODELS / file, threads=1)
    if "BiLSTM, ONNX int8" in methods and (MODELS / "bigram.npz").exists():
        lm = BigramLM(MODELS / "bigram.npz", [len(f) for f in vocab.forms])
        methods[SHIPPED] = FusionScorer(methods["BiLSTM, ONNX int8"], lm)

    results: dict[str, dict[str, object]] = {}
    texts: dict[str, list[str]] = {}
    for test in TEST_SETS:
        lines = [
            line for line in (DATA / f"{test}.txt").read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if args.limit:
            lines = lines[: args.limit]
        texts[test] = lines
        for name, scorer in methods.items():
            metrics = score(Restorer(vocab, scorer), lines, vocab)
            results.setdefault(test, {})[name] = metrics
            print(
                f"{test:13} {name:32} words {metrics['word_accuracy']:.2%}  "
                f"needing a choice {metrics['ambiguous_accuracy']:.2%}  "
                f"sentences {metrics['sentence_accuracy']:.2%}  {metrics['words_per_second']:,.0f} words/s",
                flush=True,
            )
    if SHIPPED in methods:
        shipped = Restorer(vocab, methods[SHIPPED])
        pairs = [
            (typed, expected)
            for typed, expected in (
                line.split("\t")
                for line in TEENCODE.read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#")
            )
        ]
        teen: dict[str, object] = {
            "off": chat(shipped, pairs, teencode=False),
            "on": chat(shipped, pairs, teencode=True),
            "messages": len(pairs),
        }
        for test, lines in texts.items():
            teen[test] = rewrites(shipped, lines)
        results["teencode"] = teen
        off, on = teen["off"], teen["on"]
        print(f"teencode  chat words off {off['word_accuracy']:.2%}  on {on['word_accuracy']:.2%}")  # type: ignore[index]
        for test in texts:
            print(f"teencode  rewrites in {test}: {teen[test]}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    if not args.limit:
        # What the API reports about the model it serves: size, the unsure threshold, headline numbers.
        export = RESULTS / "export.json"
        card = json.loads(export.read_text(encoding="utf-8")) if export.exists() else {}
        card["unsure_below"] = UNSURE_BELOW
        card["metrics"] = {
            test: {name: {k: round(float(m[k]), 4) for k in SUMMARY} for name, m in by_method.items()}  # type: ignore[arg-type]
            for test, by_method in results.items()
            if test in TEST_SETS
        }
        if "teencode" in results:
            teen = results["teencode"]
            card["teencode"] = {
                "messages": teen["messages"],
                "word_accuracy_off": round(teen["off"]["word_accuracy"], 4),  # type: ignore[index]
                "word_accuracy_on": round(teen["on"]["word_accuracy"], 4),  # type: ignore[index]
            }
        (MODELS / "model.json").write_text(
            json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        (RESULTS / "README.md").write_text(report(results, card), encoding="utf-8")


SUMMARY = ("word_accuracy", "ambiguous_accuracy", "sentence_accuracy", "flagged_share", "errors_flagged")
TEST_SETS = {
    "test-news": "3,323 sentences from UD Vietnamese-VTB (news), with capitals and punctuation",
    "test-everyday": "500 held-out Common Voice sentences: everyday and spoken Vietnamese, with capitals",
    "test-wiki": "10,000 held-out Wikipedia passages, lowercase without punctuation like the training text",
}
SHIPPED = "BiLSTM int8 + bigram (shipped)"
TEENCODE = ROOT / "tests" / "data" / "teencode.tsv"


def report(results: dict[str, dict[str, dict[str, object]]], card: dict[str, object]) -> str:
    """results/README.md: every number, regenerated by this script."""

    def pct(value: object) -> str:
        return f"{float(value):.2%}".replace("%", " %")  # type: ignore[arg-type]

    lines = [
        "# Results",
        "",
        "Written by `python train/evaluate.py --torch`. Every method runs through the same `Restorer`",
        "pipeline that serves the API, on text it never saw in training: the numbers a user gets.",
        "Speed is one CPU thread, whole pipeline included (tokenizing, scoring, case matching).",
        "",
    ]
    for test, description in TEST_SETS.items():
        by_method = results[test]
        if not isinstance(by_method, dict) or not by_method:
            continue
        first = next(iter(by_method.values()))
        lines += [
            f"## {test}",
            "",
            f"{description}: {int(first['words']):,} words, "  # type: ignore[call-overload]
            f"{int(first['ambiguous_words']):,} of them with more than one possible form.",  # type: ignore[call-overload]
            "",
            "| Method | Words right | Words needing a choice | Whole sentences right | Words per second |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, m in by_method.items():
            lines.append(
                f"| {name} | {pct(m['word_accuracy'])} | {pct(m['ambiguous_accuracy'])} | "
                f"{pct(m['sentence_accuracy'])} | {float(m['words_per_second']):,.0f} |"  # type: ignore[arg-type]
            )
        if SHIPPED in by_method:
            m = by_method[SHIPPED]
            lines += [
                "",
                f"Unsure words: the page underlines a word when the model gives its choice less than "
                f"{card['unsure_below']:.0%} probability. Here that is {pct(m['flagged_share'])} of words, "
                f"and they hold {pct(m['errors_flagged'])} of the mistakes; the words it was sure about "
                f"are right {pct(m['confident_accuracy'])} of the time.",
                "",
                "Most common mistakes of the shipped model:",
                "",
                "| Should be | Wrote | Times |",
                "|---|---|---:|",
            ]
            for ref, out, n in m["top_errors"]:  # type: ignore[attr-defined]
                lines.append(f"| {ref} | {out} | {n} |")
        lines.append("")
    if "teencode" in results:
        teen = results["teencode"]
        on, off = teen["on"], teen["off"]
        lines += [
            "## Teencode",
            "",
            f"{teen['messages']} chat messages written by hand (`tests/data/teencode.tsv`), typed",
            "without marks and in teencode, against the standard text. A word counts as right",
            "when it appears, in order, in the output.",
            "",
            "| Shipped model | Words right | Whole messages right |",
            "|---|---:|---:|",
            f"| Teencode rewriting off | {pct(off['word_accuracy'])} | {pct(off['sentence_accuracy'])} |",  # type: ignore[index]
            f"| Teencode rewriting on | {pct(on['word_accuracy'])} | {pct(on['sentence_accuracy'])} |",  # type: ignore[index]
            "",
            "Rewrites on ordinary text, where every one is a mistake:",
            "",
        ]
        for test in TEST_SETS:
            if test in teen:
                r = teen[test]
                common = ", ".join(f"{word} ({n})" for word, n in r["most_common"]) or "none"  # type: ignore[index]
                lines.append(
                    f"- {test}: {r['rewritten']:,} of {r['words']:,} words "  # type: ignore[index]
                    f"({r['rewritten'] / r['words']:.3%}). Most common: {common}."  # type: ignore[index, operator]
                )
        lines.append("")
    if "int8_megabytes" in card:
        lines += [
            "## Export",
            "",
            f"{int(card['parameters']):,} parameters. ONNX fp32 {card['fp32_megabytes']} MB, "  # type: ignore[call-overload]
            f"int8 {card['int8_megabytes']} MB. On 1,000 validation passages the fp32 graph differs from "
            f"PyTorch by at most {float(card['fp32_max_probability_difference']):.1e} in probability "  # type: ignore[arg-type]
            f"and makes the same choice {pct(card['fp32_same_choice'])} of the time; int8 makes the same "
            f"choice {pct(card['int8_same_choice'])} of the time (syllables that need a choice).",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
