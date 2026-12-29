# Looped vs. regular transformer: can a looped model think longer?

A looped transformer reuses the same layers several times. So its depth can
change at test time without retraining. This project asks:

> If you train a 4-layer model looped 3 times, do extra loops at test time
> help on problems harder than any it saw in training?

And if naive looping fails: does training with a random loop count and
input injection fix it?

## Task: variable chains

```
c=b  x=7  b=a  a=4  y=x  ...  SEP  c      -> 4
```

The model follows `c -> b -> a -> 4`. The number of steps is the hop count.
Each example has 32 shuffled assignments (distractor chains fill the rest),
so every input is 66 tokens. Train on 1-8 hops, test on 1-16.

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
python run_all.py                   # 4 models x 3 seeds, then eval and plots
python run_all.py --seeds 0         # quicker: 1 seed
```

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
