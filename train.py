"""Train one experiment model for one seed.

    python train.py --model loop4x3_fix --seed 0

Saves runs/<model>_s<seed>.pt (weights + config) and a .jsonl training log.
"""

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from data import ChainTask
from model import EXPERIMENTS, build_model


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--train-hops", type=int, nargs=2, default=[1, 8], metavar=("MIN", "MAX"))
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def quick_eval(model, task, hops, n_loops, device, n=512, seed=1234):
    """Accuracy on n fresh examples with a fixed seed."""
    model.eval()
    x, y = task.batch(n, hops, random.Random(seed))
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        pred = model(x.to(device), n_loops=n_loops).argmax(-1)
    model.train()
    return (pred.cpu() == y).float().mean().item()


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = args.device

    task = ChainTask()
    model, (lo, hi) = build_model(args.model, task)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.model}_s{args.seed}"
    log_f = open(out / f"{run_name}.jsonl", "w")
    print(f"{run_name}: {model.n_params() / 1e6:.2f}M params, train loops {lo}-{hi}, device {device}")

    hop_range = tuple(args.train_hops)
    t0 = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        x, y = task.batch(args.batch, hop_range, rng)
        x, y = x.to(device), y.to(device)
        n_loops = rng.randint(lo, hi)

        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(x, n_loops=n_loops).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            rec = {
                "step": step + 1,
                "loss": loss.item(),
                "acc_train_hops": quick_eval(model, task, hop_range, None, device),
                "acc_hardest_train_hop": quick_eval(model, task, hop_range[1], None, device),
                "elapsed_s": round(time.time() - t0, 1),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))

    log_f.close()
    torch.save(
        {
            "model": args.model,
            "seed": args.seed,
            "config": asdict(model.cfg),
            "train_loops": (lo, hi),
            "args": vars(args),
            "state_dict": model.state_dict(),
        },
        out / f"{run_name}.pt",
    )
    print(f"saved {out / run_name}.pt")


if __name__ == "__main__":
    main()
