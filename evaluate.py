"""Evaluate every checkpoint on the hops x test-loops grid.

    python evaluate.py --runs runs --out results/results.csv

Dense models get 1 pass only. Looped models get each count in --loops.
All models see the same test examples (fixed seed per hop count).
"""

import argparse
import csv
import random
from pathlib import Path

import torch

from data import ChainTask
from model import LoopedTransformer, ModelConfig


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/results.csv")
    p.add_argument("--hops", type=int, nargs=2, default=[1, 16], metavar=("MIN", "MAX"))
    p.add_argument("--loops", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12])
    p.add_argument("--n", type=int, default=1000, help="test examples per hop count")
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def load(path, task, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = LoopedTransformer(ModelConfig(**ckpt["config"]), task.vocab_size, task.seq_len, task.n_classes)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def accuracy(model, data, n_loops, device, batch):
    correct = 0
    for x, y in data:
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(xb, n_loops=n_loops).argmax(-1).cpu()
            correct += (pred == y[i:i + batch]).sum().item()
    return correct / sum(len(y) for _, y in data)


def main(argv=None):
    args = get_args(argv)
    task = ChainTask()
    # Fixed test set: one seed per hop count, shared by every model.
    test = {h: task.batch(args.n, h, random.Random(10_000 + h)) for h in range(args.hops[0], args.hops[1] + 1)}

    ckpts = sorted(Path(args.runs).glob("*.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints in {args.runs}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "train_loops", "hops", "test_loops", "accuracy"])
        for path in ckpts:
            model, ckpt = load(path, task, args.device)
            lo, hi = ckpt["train_loops"]
            looped = hi > 1
            loop_list = args.loops if looped else [1]
            for n_loops in loop_list:
                accs = {h: accuracy(model, [data], n_loops, args.device, args.batch) for h, data in test.items()}
                for h, acc in accs.items():
                    w.writerow([ckpt["model"], ckpt["seed"], f"{lo}-{hi}", h, n_loops, f"{acc:.4f}"])
                print(f"{path.stem} loops={n_loops:2d}  " + " ".join(f"h{h}={a:.2f}" for h, a in accs.items()))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
