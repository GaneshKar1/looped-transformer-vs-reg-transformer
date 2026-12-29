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
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--train-hops", type=int, nargs=2, default=[1, 8], metavar=("MIN", "MAX"))
    p.add_argument("--query-only", action="store_true",
                   help="train on the query answer only (default: on every position's answer)")
    p.add_argument("--curriculum-start", type=int, default=0,
                   help="first max hop count; 0 = no curriculum (train on all hops from step 0)")
    p.add_argument("--curriculum-every", type=int, default=250, help="steps between curriculum checks")
    p.add_argument("--curriculum-threshold", type=float, default=0.9,
                   help="raise max hops when accuracy on the current max reaches this")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def lr_at(step, args):
    """Warmup, constant, then cosine decay over the last 20% of steps.
    The long constant phase matters: the curriculum can need many steps,
    and a full-length cosine would shrink the lr before it finishes."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    decay_start = int(0.8 * args.steps)
    if step < decay_start:
        return args.lr
    t = (step - decay_start) / max(1, args.steps - decay_start)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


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
    # Curriculum: train on hops [min, cur_max]; raise cur_max when the model
    # gets the current max right. Every model uses the same rule.
    cur_max = hop_range[1] if args.curriculum_start <= 0 else min(args.curriculum_start, hop_range[1])
    reached = {cur_max: 0}  # max hop count -> step it was reached
    t0 = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        all_pos = not args.query_only
        x, y = task.batch(args.batch, (hop_range[0], cur_max), rng, all_positions=all_pos)
        x, y = x.to(device), y.to(device)
        n_loops = rng.randint(lo, hi)

        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x, n_loops=n_loops, all_positions=all_pos).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if cur_max < hop_range[1] and (step + 1) % args.curriculum_every == 0:
            acc = quick_eval(model, task, cur_max, None, device, n=256, seed=step)
            if acc >= args.curriculum_threshold:
                cur_max += 1
                reached[cur_max] = step + 1
                print(f"step={step + 1} curriculum: max hops -> {cur_max} (acc at {cur_max - 1} hops = {acc:.2f})")

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            rec = {
                "step": step + 1,
                "loss": loss.item(),
                "cur_max_hops": cur_max,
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
            "curriculum_reached": reached,
            "args": vars(args),
            "state_dict": model.state_dict(),
        },
        out / f"{run_name}.pt",
    )
    print(f"saved {out / run_name}.pt")


if __name__ == "__main__":
    main()
