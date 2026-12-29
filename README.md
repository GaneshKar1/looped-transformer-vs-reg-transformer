# Looped vs. regular transformer: can a looped model think longer?

A looped transformer reuses the same layers several times. So its depth can
change at test time without retraining. This project asks:

> If you train a 4-layer model looped 3 times, do extra loops at test time
> help on problems harder than any it saw in training?

And if naive looping fails: does training with a random loop count and
input injection fix it?

## Task: variable chains

```
c=b  x=7  b=a  a=4  y=x  ...  ?=c      -> 4
```

The model follows `c -> b -> a -> 4`. The number of steps is the hop count.
Each example has 64 shuffled assignments plus the query, so every input is
65 positions. Short distractor chains (1-8 hops) fill the unused slots.
Train on 1-8 hops, test on 1-16.

Each position is one assignment: the model adds an lhs embedding and an rhs
embedding. There is no positional embedding, because the assignments are an
unordered set. The query is the assignment `? = c`, in the last position.

Training uses every position's answer (what its lhs resolves to), not only
the query's. Evaluation scores only the query.

## Results (seed 0 only)

**Naive looping scales with test-time loops. The "fix" does not.** One seed
only, so treat these numbers as preliminary.

Accuracy on the query, 1,000 test examples per hop count. Training used 1-8 hops.

| Model | Test loops | 8 hops | 10 hops | 12 hops | 14 hops | 16 hops |
|---|---|---|---|---|---|---|
| `dense12` | 1 | 1.00 | 0.35 | 0.12 | 0.13 | 0.13 |
| `dense4` | 1 | 1.00 | 0.15 | 0.13 | 0.12 | 0.11 |
| `loop4x3` | 3 (train) | 1.00 | 0.96 | 0.35 | 0.20 | 0.21 |
| `loop4x3` | 4 | 1.00 | 1.00 | 0.99 | 0.60 | 0.34 |
| `loop4x3` | 6 | 1.00 | 1.00 | 1.00 | 0.96 | 0.81 |
| `loop4x3` | 12 | 1.00 | 1.00 | 0.99 | 0.93 | 0.78 |
| `loop4x3_fix` | 3 (train) | 1.00 | 0.98 | 0.72 | 0.37 | 0.23 |
| `loop4x3_fix` | 6 | 1.00 | 0.98 | 0.78 | 0.41 | 0.20 |
| `loop4x3_fix` | 12 | 1.00 | 0.96 | 0.74 | 0.39 | 0.19 |

Chance is about 0.10-0.14.

What this shows:

1. Both dense models hit a wall right after the training range: chance from 11 hops on.
2. `loop4x3` (fixed 3 loops in training, 1/3 of `dense12`'s parameters)
   keeps improving up to 6 test loops: 81% on 16 hops vs. 13% for `dense12`.
   Extra loops past 6 don't hurt much (78% at 12 loops). It doesn't collapse.
3. `loop4x3_fix` (random 1-5 loops, input injection) generalizes better at its
   training compute, but it stops improving after 4 loops and tops out near
   45% on hops 12-16. This is the opposite of my hypothesis.
4. Each loop of `loop4x3` adds about 3 hops of reach at first: 1 loop solves
   3 hops, 2 loops 7, 3 loops 9-10, 4 loops 12-13.

Open questions:

- Is this stable across seeds? (`python run_all.py --seeds 0 1 2`)
- Does training on every position's answer cause the stable looping? Each
  position's state is pushed toward "my resolved value", which may act as
  a fixed point that extra loops keep. Ablation: `--query-only`.
- Why does the fix saturate? Input injection or the random loop count?
  Ablation: train each part alone.

![Accuracy on hops 12-16 vs test loops](results/compute.png)
![loop4x3: one line per test loop count](results/loops_loop4x3.png)
![All models at training compute](results/main.png)

## Design notes (what failed first)

These changes came from GPU smoke tests. Each fixed a real failure.

1. **One position per assignment.** With 2 tokens per assignment, `dense4`
   didn't learn even 1-hop problems in 3k steps. It had to copy each rhs onto
   its lhs before any lookup could work.
2. **More distractor chains.** With 32 assignments and long distractors, an
   input had only about 4 chains. Guessing a digit that appears in the input
   gave about 27% for free. With 64 assignments and distractors of 1-8 hops,
   that floor is about 13%.
3. **Learning rate 1e-3.** At 3e-4, 2-hop accuracy stayed flat. At 1e-3 it
   jumped from 16% to 100% around step 2,200.
4. **Train on all positions.** With the query answer only, `dense12` needed
   about 3.5k steps per extra hop, even with a hop curriculum. With all
   positions, it solves 1-8 hops in about 4k steps. Distractors stay at
   8 hops or fewer, so training never shows a chain longer than 8.

Sanity check: `dense12` gets 100% on 1-8 hops, 73% on 9 hops, and about
11% (chance) on 10-16 hops.

## Models

| Name | Unique layers | Loops | Params | Purpose |
|---|---|---|---|---|
| `dense12` | 12 | 1 | 9.5M | same compute |
| `dense4` | 4 | 1 | 3.2M | same params |
| `loop4x3` | 4 | 3 (fixed) | 3.2M | naive looping |
| `loop4x3_fix` | 4 | 1-5 random, input injection | 3.3M | looping with the fix |

All models: d_model 256, 4 heads, pre-LayerNorm, bidirectional attention.

## Run

```
pip install -r requirements.txt     # for GPU, install torch from pytorch.org first
python run_all.py                   # 4 models x seed 0, then eval and plots
python run_all.py --seeds 0 1 2     # add seeds 1 and 2 (seed 0 is skipped)
```

Each run is 10k steps. On an RTX 4050 Laptop GPU, `dense12` takes about
10 minutes and the whole 1-seed run takes about 35-45 minutes.

Single pieces:

```
python train.py --model loop4x3_fix --seed 0
python evaluate.py --runs runs --out results/results.csv
python plot.py --csv results/results.csv --out results
```

`run_all.py` skips finished checkpoints, so you can stop and restart it.

## Outputs

- `runs/<model>_s<seed>.pt` and `.jsonl` training logs
- `results/results.csv`: `model, seed, train_loops, hops, test_loops, accuracy`
- `results/main.png`: accuracy vs hops at training compute
- `results/loops_<model>.png`: one line per test loop count
- `results/compute.png`: accuracy on hops 12-16 vs test loop count

## Files

| File | What it does |
|---|---|
| `data.py` | chain task generator |
| `model.py` | `LoopedTransformer` and the 4 experiment configs |
| `train.py` | trains one model, one seed |
| `evaluate.py` | hops x test-loops grid on a fixed test set |
| `plot.py` | the 3 plots |
| `run_all.py` | runs everything |
