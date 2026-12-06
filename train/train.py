"""Train the diacritics tagger on CPU.

    python train/train.py --steps 3600            # about an hour on 2 CPU cores
    python train/train.py --resume --steps 3600 --lr 1e-3 --seed 2027 --everyday   # warm restart

Writes checkpoints/best.pt (best validation score) and checkpoints/log.jsonl (one line per
evaluation), so a run can be inspected and compared afterwards. --resume starts from best.pt with a
fresh optimizer and learning-rate schedule (a warm restart) and appends to the same log.

--everyday mixes Common Voice sentences (data/everyday-train.txt) into every batch, because Wikipedia
hardly says "tôi", "bạn" or "nhé". The checkpoint is then chosen on the mean of the Wikipedia and the
everyday validation accuracy, so neither kind of text is traded away for the other.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from model import DiacriticTagger
from prepare_data import encode
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "checkpoints"


def candidate_table(vocab: dict[str, object]) -> torch.Tensor:
    rows: list[list[int]] = vocab["candidates"]  # type: ignore[assignment]
    k = int(vocab["max_candidates"])  # type: ignore[call-overload]
    table = torch.zeros(len(rows), k, dtype=torch.long)
    for i, row in enumerate(rows):
        table[i, : len(row)] = torch.tensor(row)
    return table


@torch.no_grad()
def accuracy(model: DiacriticTagger, x: np.ndarray, y: np.ndarray, batch: int = 512) -> float:
    """Share of syllables that need a choice where the model chose right."""
    model.eval()
    right = total = 0
    for start in range(0, len(x), batch):
        xb = torch.from_numpy(x[start : start + batch]).long()
        yb = torch.from_numpy(y[start : start + batch]).long()
        lengths = (xb > 0).sum(1).clamp(min=1)
        logits = model(xb, lengths)
        mask = yb >= 0
        right += int((logits.argmax(-1)[mask] == yb[mask]).sum())
        total += int(mask.sum())
    model.train()
    return right / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--embedding", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/best.pt")
    parser.add_argument("--everyday", action="store_true", help="mix in Common Voice sentences")
    parser.add_argument("--everyday-batch", type=int, default=32, help="of each batch, sentences from it")
    parser.add_argument("--out", type=Path, default=OUT, help="where the checkpoint and the log go")
    args = parser.parse_args()
    out: Path = args.out

    random.seed(args.seed)
    np.random.seed(args.seed)  # noqa: NPY002 - the shipped model was trained with this exact sequence
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    vocab = json.loads((DATA / "vocab.json").read_text(encoding="utf-8"))
    data = np.load(DATA / "train.npz")
    x, y = data["x"], data["y"]
    vx, vy = encode(lines(DATA / "val.txt"), vocab)
    if args.everyday:
        ex, ey = encode(lines(DATA / "everyday-train.txt"), vocab)
        evx, evy = encode(lines(DATA / "everyday-val.txt"), vocab)
    wiki_batch = args.batch - (args.everyday_batch if args.everyday else 0)

    table = candidate_table(vocab)
    model = DiacriticTagger(table, int(vocab["outputs"]), embedding=args.embedding, hidden=args.hidden)
    first_step, first_minutes, best = 0, 0.0, 0.0
    selection = "wikipedia and everyday" if args.everyday else "wikipedia"
    if args.resume:  # steps, minutes and the best score carry on from the previous run
        saved = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(saved["state"])
        last = json.loads((out / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        first_step, first_minutes = last["step"], last["minutes"]
        if saved.get("selection", "wikipedia") == selection:  # else the scores are not comparable
            best = float(saved["score"] if "score" in saved else saved["val"])
    params = sum(p.numel() for p in model.parameters())
    decay = [p for n, p in model.named_parameters() if p.dim() > 1 and "embed" not in n and "out" not in n]
    rest = [
        p for n, p in model.named_parameters() if not (p.dim() > 1 and "embed" not in n and "out" not in n)
    ]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0}], lr=args.lr
    )

    def rate(step: int) -> float:  # linear warm-up, then cosine down to 5 %
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    out.mkdir(exist_ok=True)
    log = (out / "log.jsonl").open("a" if args.resume else "w", encoding="utf-8")
    config = {**vars(args), "out": str(out), "parameters": params, "train_windows": len(x)}
    print(json.dumps(config))
    order = np.random.permutation(len(x))  # noqa: NPY002
    seen, started = 0, time.time()
    running = 0.0
    for step in range(args.steps):
        if seen + wiki_batch > len(order):
            order, seen = np.random.permutation(len(x)), 0  # noqa: NPY002
        index = order[seen : seen + wiki_batch]
        seen += wiki_batch
        xs, ys = x[index], y[index]
        if args.everyday:
            pick = np.random.randint(0, len(ex), args.everyday_batch)  # noqa: NPY002
            xs, ys = np.concatenate([xs, ex[pick]]), np.concatenate([ys, ey[pick]])
        xb = torch.from_numpy(xs).long()
        yb = torch.from_numpy(ys).long()
        lengths = (xb > 0).sum(1).clamp(min=1)
        width = int(lengths.max())
        logits = model(xb[:, :width], lengths)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), yb[:, :width].reshape(-1), ignore_index=-100
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        value = loss.item()
        running = 0.98 * running + 0.02 * value if step else value
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            acc = accuracy(model, vx, vy)
            record = {
                "step": first_step + step + 1,
                "windows_seen": (first_step + step + 1) * args.batch,
                "minutes": round(first_minutes + (time.time() - started) / 60, 1),
                "loss": round(running, 4),
                "val_ambiguous_accuracy": round(acc, 5),
                "lr": scheduler.get_last_lr()[0],
            }
            score = acc
            if args.everyday:
                record["val_everyday_accuracy"] = round(accuracy(model, evx, evy), 5)
                score = (acc + record["val_everyday_accuracy"]) / 2
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            if score > best:
                best = score
                checkpoint = {"state": model.state_dict(), "config": config, "val": acc}
                torch.save({**checkpoint, "score": score, "selection": selection}, out / "best.pt")
    print(f"best validation score ({selection}): {best:.4%}")


def lines(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    main()
