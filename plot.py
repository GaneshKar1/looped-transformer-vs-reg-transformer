"""Make the 3 plots from results/results.csv.

    python plot.py --csv results/results.csv --out results

1. main.png     accuracy vs hops, each model at its training loop count
2. loops_<model>.png  accuracy vs hops, one line per test loop count
3. compute.png  accuracy on the hardest hops vs test loop count
Every line is the mean over seeds; the band is +/- 1 std.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_ORDER = ["dense12", "dense4", "loop4x3", "loop4x3_fix"]


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/results.csv")
    p.add_argument("--out", default="results")
    p.add_argument("--train-max-hops", type=int, default=8)
    p.add_argument("--hard-hops", type=int, nargs=2, default=[12, 16], metavar=("MIN", "MAX"))
    return p.parse_args(argv)


def load(path):
    # acc[(model, test_loops, hops)] -> list of accuracies (one per seed)
    acc = defaultdict(list)
    train_loops = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            acc[(r["model"], int(r["test_loops"]), int(r["hops"]))].append(float(r["accuracy"]))
            lo, hi = map(int, r["train_loops"].split("-"))
            train_loops[r["model"]] = round((lo + hi) / 2)
    return acc, train_loops


def line(ax, xs, samples, label, **kw):
    m = [mean(s) for s in samples]
    sd = [pstdev(s) if len(s) > 1 else 0.0 for s in samples]
    (l,) = ax.plot(xs, m, marker="o", ms=3, label=label, **kw)
    ax.fill_between(xs, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], alpha=0.15, color=l.get_color())


def style(ax, train_max, xlabel="hops (chain length)"):
    ax.axvspan(train_max + 0.5, ax.get_xlim()[1], color="0.9", zorder=0, label="_ood")
    ax.axhline(0.1, color="0.5", ls=":", lw=1)  # chance
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=8)


def main(argv=None):
    args = get_args(argv)
    acc, train_loops = load(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODEL_ORDER if m in train_loops] + [m for m in train_loops if m not in MODEL_ORDER]
    hops = sorted({h for (_, _, h) in acc})

    # 1. Each model at its training loop count.
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in models:
        L = train_loops[m]
        line(ax, hops, [acc[(m, L, h)] for h in hops], f"{m} ({L} loop{'s' * (L > 1)})")
    style(ax, args.train_max_hops)
    ax.set_title("Accuracy at training compute (grey = harder than training)")
    fig.tight_layout()
    fig.savefig(out / "main.png", dpi=150)

    # 2. Looped models: one line per test loop count.
    looped = [m for m in models if len({l for (mm, l, _) in acc if mm == m}) > 1]
    for m in looped:
        fig, ax = plt.subplots(figsize=(6, 4))
        loops = sorted({l for (mm, l, _) in acc if mm == m})
        cmap = plt.get_cmap("viridis", len(loops))
        for i, L in enumerate(loops):
            line(ax, hops, [acc[(m, L, h)] for h in hops], f"{L} loops", color=cmap(i))
        style(ax, args.train_max_hops)
        ax.set_title(f"{m}: accuracy vs hops for each test loop count")
        fig.tight_layout()
        fig.savefig(out / f"loops_{m}.png", dpi=150)

    # 3. Hardest hops: accuracy vs test loops (dense models as flat lines).
    lo, hi = args.hard_hops
    hard = [h for h in hops if lo <= h <= hi]
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in models:
        loops = sorted({l for (mm, l, _) in acc if mm == m})
        per_seed = lambda L: [mean(v) for v in zip(*[acc[(m, L, h)] for h in hard])]
        if len(loops) > 1:
            line(ax, loops, [per_seed(L) for L in loops], m)
        else:
            ax.axhline(mean(per_seed(loops[0])), ls="--", lw=1, label=f"{m} (fixed)", color=f"C{models.index(m)}")
    ax.axhline(0.1, color="0.5", ls=":", lw=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("test loop count")
    ax.set_ylabel(f"accuracy, hops {lo}-{hi}")
    ax.set_title("Does thinking longer help on the hardest problems?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "compute.png", dpi=150)
    print(f"wrote plots to {out}")


if __name__ == "__main__":
    main()
