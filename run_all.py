"""Train all models for all seeds, then evaluate and plot.

    python run_all.py                    # 4 models x 1 seed (seed 0)
    python run_all.py --seeds 0 1 2      # add seeds 1 and 2 later (seed 0 is skipped)
    python run_all.py --steps 300 --out-root smoke   # pipeline smoke test

Finished checkpoints are skipped, so you can stop and restart.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from model import EXPERIMENTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(EXPERIMENTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--out-root", default=".", help="runs/ and results/ go here")
    args, extra = p.parse_known_args()  # extra args go to train.py

    root = Path(args.out_root)
    runs, results = root / "runs", root / "results"
    py = sys.executable
    for seed in args.seeds:
        for m in args.models:
            if (runs / f"{m}_s{seed}.pt").exists():
                print(f"skip {m}_s{seed} (done)")
                continue
            subprocess.run([py, "train.py", "--model", m, "--seed", str(seed),
                            "--steps", str(args.steps), "--out", str(runs), *extra], check=True)
    subprocess.run([py, "evaluate.py", "--runs", str(runs), "--out", str(results / "results.csv")], check=True)
    subprocess.run([py, "plot.py", "--csv", str(results / "results.csv"), "--out", str(results)], check=True)


if __name__ == "__main__":
    main()
