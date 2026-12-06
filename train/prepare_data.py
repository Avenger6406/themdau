"""Build the training data, the vocabulary and the test sets.

Sources (downloaded, never committed):
- viwik18: Vietnamese Wikipedia (August 2018), cleaned to lowercase words by NTT123
  (https://github.com/NTT123/viwik18), CC BY-SA. Training, validation and the in-domain test set
  come from different files of it, so no article is in two splits.
- UD Vietnamese-VTB: 3,323 news and story sentences with their original case and punctuation
  (https://github.com/UniversalDependencies/UD_Vietnamese-VTB), CC BY-SA 4.0. The out-of-domain test.
- Common Voice: the Vietnamese sentences people contributed to Mozilla Common Voice
  (https://github.com/common-voice/common-voice, server/data/vi), CC0. Everyday and spoken language
  ("tôi", "bạn", "nhé") that an encyclopedia barely uses: mixed into training, with 500 sentences
  kept for validation and 500 as a third test set.

Labels cost nothing: removing diacritics is deterministic, so any Vietnamese text is a labelled
example of putting them back.

    python train/prepare_data.py --windows 1000000
    python train/prepare_data.py --everyday-only     # just the Common Voice files
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from themdau.text import is_vietnamese_word, strip_diacritics, tokenize

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
DATA = ROOT / "data"
WIKI_REPO = "https://github.com/NTT123/viwik18"
UD_REPO = "https://github.com/UniversalDependencies/UD_Vietnamese-VTB"
CV_REPO = "https://github.com/common-voice/common-voice"
EVERYDAY_HELD_OUT = 500  # sentences for validation, and as many again for the test
WINDOW = 48  # syllables per training example
INPUTS = 20_000  # most frequent unmarked syllables; rarer words are copied unchanged (99.3 % coverage)
MAX_CANDIDATES = 16
MIN_COUNT = 5  # rarer accented forms are typos more often than words
MIN_SHARE = 0.001  # ... and so are forms below 0.1 % of their unmarked syllable ("đựoc" for "được")


def fetch(repo: str) -> Path:
    target = CACHE / repo.rsplit("/", 1)[-1]
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", repo, str(target)], check=True)  # noqa: S603, S607
    return target


def windows_from(path: Path, limit_bytes: int | None = None) -> list[list[str]]:
    """Cut one corpus file into examples of up to WINDOW words. Sections are separated by two spaces."""
    # The corpus was split into files by bytes, so a character can be cut at a file edge.
    with path.open(encoding="utf-8", errors="ignore") as handle:
        text = handle.read(limit_bytes) if limit_bytes else handle.read()
    out: list[list[str]] = []
    for section in text.split("  "):
        words = section.split()
        for start in range(0, len(words), WINDOW):
            chunk = words[start : start + WINDOW]
            if len(chunk) >= 4:
                out.append(chunk)
    return out


def build_vocab(windows: list[list[str]]) -> dict[str, object]:
    """Input syllables (no marks), the forms each can take, and an output id for every form the model
    must choose between. A syllable with one form (most of them) needs no choice: its output is
    shared id 1, and the model only learns from it as context."""
    counts = Counter(word for window in windows for word in window)
    forms: dict[str, Counter[str]] = defaultdict(Counter)
    for word, n in counts.items():
        if is_vietnamese_word(word):
            forms[strip_diacritics(word)][word] += n
    frequent = sorted(forms, key=lambda w: -sum(forms[w].values()))[:INPUTS]
    inputs = ["<pad>", "<unk>", *frequent]
    choices: list[list[str]] = [[], []]
    candidates: list[list[int]] = [[0], [0]]
    outputs = 2  # 0: padding, 1: the only form of an unambiguous syllable
    for plain in frequent:
        total = sum(forms[plain].values())
        kept = [
            f
            for f, n in forms[plain].most_common(MAX_CANDIDATES)
            if n >= MIN_COUNT and n >= MIN_SHARE * total
        ]
        kept = kept or [forms[plain].most_common(1)[0][0]]
        choices.append(kept)
        if len(kept) == 1:
            candidates.append([1])
        else:
            candidates.append(list(range(outputs, outputs + len(kept))))
            outputs += len(kept)
    return {
        "window": WINDOW,
        "max_candidates": MAX_CANDIDATES,
        "inputs": inputs,
        "forms": choices,
        "candidates": candidates,
        "outputs": outputs,
    }


def encode(windows: list[list[str]], vocab: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    """x: input syllable ids; y: index of the right form among that input's forms (-100: nothing to learn)."""
    inputs: list[str] = vocab["inputs"]  # type: ignore[assignment]
    choices: list[list[str]] = vocab["forms"]  # type: ignore[assignment]
    in_id = {w: i for i, w in enumerate(inputs)}
    position = [{f: k for k, f in enumerate(row)} for row in choices]
    x = np.zeros((len(windows), WINDOW), dtype=np.int32)
    y = np.full((len(windows), WINDOW), -100, dtype=np.int16)
    for n, window in enumerate(windows):
        for t, word in enumerate(window):
            i = in_id.get(strip_diacritics(word), 1)
            x[n, t] = i
            if i > 1 and len(choices[i]) > 1:
                y[n, t] = position[i].get(word, -100)
    return x, y


def common_voice() -> Path:
    """Only the Vietnamese sentence file of the (large) Common Voice repository."""
    target = CACHE / "common-voice"
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        clone = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", CV_REPO, str(target)]
        subprocess.run(clone, check=True)  # noqa: S603
        subprocess.run(["git", "-C", str(target), "sparse-checkout", "set", "server/data/vi"], check=True)  # noqa: S603, S607
    return target / "server" / "data" / "vi" / "sentence-collector.txt"


def everyday() -> None:
    """Common Voice sentences: training and validation as lowercase words like the Wikipedia windows,
    the test with case and punctuation like the news test. Duplicates (ignoring case and punctuation)
    are dropped first, so no sentence is in two splits."""
    unique: dict[tuple[str, ...], str] = {}
    for line in common_voice().read_text(encoding="utf-8").splitlines():
        words = tuple(t.text.lower() for t in tokenize(line) if t.is_word)
        if len(words) >= 3:
            unique.setdefault(words, line.strip())
    keys = sorted(unique)
    order = np.random.default_rng(2026).permutation(len(keys))
    val = [keys[i] for i in order[:EVERYDAY_HELD_OUT]]
    test = [unique[keys[i]] for i in order[EVERYDAY_HELD_OUT : 2 * EVERYDAY_HELD_OUT]]
    train = [keys[i] for i in order[2 * EVERYDAY_HELD_OUT :]]
    DATA.mkdir(exist_ok=True)
    for name, rows in (("everyday-train", train), ("everyday-val", val)):
        (DATA / f"{name}.txt").write_text("\n".join(" ".join(w) for w in rows) + "\n", encoding="utf-8")
    (DATA / "test-everyday.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    print(f"everyday: train {len(train):,}, val {len(val):,}, test {len(test):,} sentences")


def ud_sentences(repo: Path) -> list[str]:
    lines = []
    for split in ("train", "dev", "test"):
        for line in (repo / f"vi_vtb-ud-{split}.conllu").read_text(encoding="utf-8").splitlines():
            if line.startswith("# text ="):
                lines.append(line.removeprefix("# text =").strip())
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=1_000_000, help="training examples to keep")
    parser.add_argument("--everyday-only", action="store_true", help="only (re)build the Common Voice files")
    args = parser.parse_args()
    everyday()
    if args.everyday_only:
        return

    wiki = fetch(WIKI_REPO) / "dataset"
    files = sorted(wiki.glob("viwik18_*"))
    train_windows: list[list[str]] = []
    for path in files[:-2]:
        train_windows += windows_from(path)
        print(f"{path.name}: {len(train_windows):,} windows")
        if len(train_windows) >= args.windows:
            break
    rng = np.random.default_rng(2026)
    keep = rng.permutation(len(train_windows))[: args.windows]
    train_windows = [train_windows[i] for i in keep]
    val_windows = windows_from(files[-2], limit_bytes=3_000_000)[:5000]
    test_windows = windows_from(files[-1], limit_bytes=6_000_000)[:10000]

    vocab = build_vocab(train_windows)
    DATA.mkdir(exist_ok=True)
    (DATA / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    x, y = encode(train_windows, vocab)
    np.savez_compressed(DATA / "train.npz", x=x, y=y)
    for name, rows in (("val", val_windows), ("test-wiki", test_windows)):
        (DATA / f"{name}.txt").write_text("\n".join(" ".join(w) for w in rows) + "\n", encoding="utf-8")
    news = ud_sentences(fetch(UD_REPO))
    (DATA / "test-news.txt").write_text("\n".join(news) + "\n", encoding="utf-8")

    syllables = int((x > 0).sum())
    ambiguous = int((y >= 0).sum())
    print(
        f"train: {len(train_windows):,} windows, {syllables:,} syllables ({ambiguous / syllables:.1%} need a "
        f"choice); vocabulary: {len(vocab['inputs']):,} inputs, {vocab['outputs']:,} outputs; "  # type: ignore[arg-type]
        f"val {len(val_windows):,}; test-wiki {len(test_windows):,}; test-news {len(news):,}"
    )


if __name__ == "__main__":
    main()
