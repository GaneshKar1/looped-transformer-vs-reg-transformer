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
