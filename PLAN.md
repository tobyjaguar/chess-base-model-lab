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

## Stage 3 design (drafted 2026-12-17, not yet approved or built)

**Question:** does pre-training pay off? Take a base model, post-train it on a small set of strong players' games, and
compare it with the same model trained on that small set alone.

**Facts gathered** (from the prepared months; no new runs):

| Both players rated at least | Games in the 3 training months | Share | Games in the validation sample |
|---|---|---|---|
| 1800 | 3,178,885 | 25.8% | 27,625 |
| 2000 | 1,066,558 | 8.7% | 9,403 |
| 2200 | 247,084 | 2.0% | 2,134 |
| 2400 | 34,301 | 0.3% | 352 |

The typical game has a lower-rated player near 1630. Stage 2 showed that a 10M model trained from scratch on 293,000 games
overfits badly, so the 2200+ set (247,000 games) should make the from-scratch model struggle: a fair test of pre-training.

**Proposed runs** (all short; a rough guess is $5 in total):

| Run | Start from | Train on | Tests |
|---|---|---|---|
| A | The 3-month 25M base (`data_3months_25m`) | Nothing more | The base, unchanged |
| B | Random weights | 2200+ games only | Specialized data alone |
| C | The base | 2200+ games, all weights, low learning rate | Pre-training plus post-training |
| D | The base | 2200+ games, LoRA adapters only | A cheaper way to do C |

**Measures**, on 2200+ games from 2016-02: loss, and how often the model's move matches the strong player's. For
forgetting: the same on ordinary games before and after. Optional: puzzle accuracy.

**Decisions to make first:**
1. The rating cut-off: 2200 (smaller, sharper test) or 2000 (four times the data).
2. The base saw these strong games during pre-training, as 2% of its data. Keep that (simple, and what GenRec does), or
   post-train on a month the base never saw (2015-10, about $0.35 to prepare).
3. Puzzles or not. The model reads a game's moves, not a board, and a puzzle gives a board. Each puzzle names its source
   game, so only puzzles whose game is in a month we have prepared can be used, and for a fair test that should be a
   month no model trained on. The puzzle file is 311 MB; how many qualify is not yet counted.
4. The validation sample has only 2,134 games at 2200+. Preparing all of 2016-02 (about $0.35) would give about 50 times more.

**To build:** a rating filter in `Games` (it must read `elo.npy`), a config option to start from a saved model, LoRA
adapters, evaluation split by rating, and tests for each.

## After this lab

Candidates for the next lab are weather, stock prices, text (TinyStories), and
the Qwen/MovieLens plan in the original outline. To be decided from what we learn here.
