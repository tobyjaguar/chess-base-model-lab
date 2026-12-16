# Plan

## Questions

1. What does a model learn, and in what order, starting from random weights?
2. Does pre-training on all games beat training only on the post-training data?
3. Does a small specialized model beat a large general model prompted to play?

## Data

Source: Lichess standard rated games, one file per month.

| Split | Month | Games in file | Compressed size | Use |
|---|---|---|---|---|
| Smoke test | 2013-01 | 121,332 | 18 MB | Pipeline checks |
| Train | 2016-01 | 4,770,357 | 872 MB | Pre-training; strong-player subset for post-training |
| Validation | 2016-02 | 5,015,361 | 908 MB | A sample, for choosing settings |
| Test | 2016-03 | 5,801,234 | 1.04 GB | A sample, for final numbers only |

- One token per move in UCI form (`e2e4`), plus a few special tokens. The
  vocabulary is about 2,000.
- Expected training set: roughly 300M tokens (estimate, to be measured).
- Drop very short games. Keep player ratings so games can be filtered by strength.
- Exclude any puzzle whose source game is in the training set.

## Stages

| Stage | Work | Done when |
|---|---|---|
| 0. Smoke test | Data pipeline, tokenizer, ~1M-parameter model | It can memorize one small batch, and a short Modal run saves and resumes a checkpoint |
| 1. Pre-train | ~10M parameters on all skill levels | Validation loss levels off; legal-move rate is plotted over training |
| 2. Scale | ~1M, 3M, 10M, 25M parameters; then vary data size | Loss is plotted against model size and data size |
| 3. Post-train | Fine-tune on strong players' games or puzzles; full vs. LoRA | Compared with the same model trained from scratch on that data only |
| 4. Evaluate | Test split, baselines, general model | Results table is in the log |

Change one variable at a time, and give every run a config file.

## Evaluation

- **Legal-move rate:** is the model's top choice legal in this position?
- **Move match:** does it equal the move the human played?
- **Puzzle accuracy:** does it find the solution?
- **Forgetting:** does loss on ordinary games rise after post-training?

Baselines: a random legal move, the most frequent move after the same recent
moves, and a large general model prompted with the game so far.

## Compute

Training runs on [Modal](https://modal.com). Data preparation runs there too, on
CPU, with data and checkpoints in a Modal Volume. The laptop only edits code and
launches jobs.

Prices listed on 2026-12-16, GPU only (CPU and memory are extra):

| GPU | Approx. $/hour |
|---|---|
| T4 | 0.54 |
| L4 | 0.74 |
| A10 | 0.99 |
| A100 40 GB | 2.19 |
| H100 | 4.29 |

The Starter plan includes $30/month in credits, and the aim is to stay within it.
Start on a cheap GPU, measure tokens per second, and work out each run's cost
before launching it. Every job gets a timeout so that a hang cannot run up a bill.

## After this lab

Candidates for the next lab are weather, stock prices, text (TinyStories), and
the Qwen/MovieLens plan in the original outline. To be decided from what we learn here.
