# Lab log

Newest first. For each run: config, GPU, time, cost, result, and what we learned.

## 2026-12-17: Parked. Next session: Stage 3, post-training

Stages 0 to 2 are done. Nothing is running on Modal. The Stage 3 design, the rating counts behind it and four decisions
to make first are in [PLAN.md](PLAN.md#stage-3-design-drafted-2026-12-17-not-yet-approved-or-built). No Stage 3 code exists yet.

- Best base model: `data_3months_25m` (26.2M parameters, loss 1.61 on new games, 99.7% legal).
- On the Modal volume `chess-base-lab`: prepared data for 2015-11, 2015-12, 2016-01 and the first 100,000 games of 2016-02,
  and every run with its snapshots. Modal's pricing page says volumes include up to 1 TiB free.
- On the laptop (`runs/`, not in git): final models for all runs; snapshots for the four `base_*` runs only.
- Spent on this lab so far: $12.33.

## 2026-12-17: Stage 2, scaling by data: done

Same 23,000 steps (1.5B tokens) in every run; only the amount of training data changes. New in the metrics: `seen_loss`,
the loss on a fixed sample of the model's own training games, beside `val_loss` on new games (2016-02).

**Less data, 10M model** (`configs/data_1of64_10m.json`, `data_1of16_10m.json`, `data_1of4_10m.json`; the earliest games of 2016-01):

| Training games | Passes | Loss on its own games | Loss on new games | Best loss on new games (step) | Top move legal | Matches human move |
|---|---|---|---|---|---|---|
| 73,283 (1/64) | 295 | 0.03 | 11.66 | 2.83 (1,000) | 80.4% | 22.9% |
| 293,135 (1/16) | 74 | 1.26 | 2.92 | 2.24 (5,000) | 93.7% | 33.2% |
| 1,172,543 (1/4) | 18 | 1.66 | 1.79 | 1.79 (23,000) | 98.8% | 44.8% |
| 4,690,172 (all, Stage 1) | 4.6 | about 1.70 | 1.72 | 1.72 (23,000) | 99.2% | 46.7% |

**More data, 25M model** (`configs/data_3months_25m.json`: 2015-11, 2015-12 and 2016-01):

| Training games | Passes | Loss on its own games | Loss on new games | Top move legal | Legal, plies 80+ | Matches human move |
|---|---|---|---|---|---|---|
| 4,690,172 (1 month, Stage 2) | 4.6 | about 1.59 | 1.63 | 99.6% | 99.0% | 48.7% |
| 12,306,872 (3 months) | 1.7 | 1.61 | 1.61 | 99.7% | 99.3% | 49.0% |

- **With too little data, more training makes the model worse.** On 1/64 of the games the loss on new games bottomed out at
  step 1,000 and then rose all the way to 11.7, worse than the 7.6 of an untrained model: it became confidently wrong.
  Its loss on its own games fell to 0.03 in the same period, which is recall, not chess.
- **The best moment to stop moves later with more data:** step 1,000 (1/64), step 5,000 (1/16), not yet reached (1/4 and up).
- **Memorizing costs real ability.** The 1/64 model ended with 80% legal moves; at its best checkpoint it had 88%.
- **More data removes the gap.** The 25M model's gap between seen and new games went from 0.04 to 0.01, and the loss on new
  games improved from 1.63 to 1.61 with no extra training steps. Extra data is what the larger model needed.
- For the one-month rows, "loss on its own games" is the average of the last training batches; `seen_loss` did not exist yet.

Cost: $6.63 for the four runs ($1.22-1.34 each for the 10M runs, $2.79 for the 25M run with two more months prepared).

Next: Stage 3, post-training. Fine-tune a base model on strong players' games or puzzles, and compare with a model trained
only on that data.

## 2026-12-17: Stage 2, scaling by model size: done

`configs/base_1m.json`, `base_3m.json`, `base_25m.json`: identical to `base_10m.json` except the model. Same data
(2016-01, 327.5M tokens), same 23,000 steps (1.5B tokens), same learning rate. Detached on Modal; 1M and 3M on an
A100 40 GB, 25M on an H100.

| Parameters | Validation loss | Top move legal | Legal, plies 80+ | Matches human move | Legal in random-move games | Illegal moves in self-play | Cost |
|---|---|---|---|---|---|---|---|
| 1.0M | 2.49 | 90.7% | 76.9% | 32.0% | 86.2% | 3.77% | $0.60 |
| 3.5M | 1.98 | 96.8% | 90.4% | 40.7% | 95.0% | 2.12% | $0.71 |
| 11.4M | 1.72 | 99.2% | 97.3% | 46.7% | 98.4% | 1.21% | $1.59 |
| 26.2M | 1.63 | 99.6% | 99.0% | 48.7% | 99.1% | 0.67% | $2.24 |

Validation numbers are from 2016-02; the last three columns of results come from `scripts/explore.py`.

- **Bigger is better, with shrinking returns.** Each step is roughly 3x the parameters; the loss fell by 0.50, then 0.27,
  then 0.09.
- **Size buys speed of learning too.** Steps to reach 95% legal: never (1M), 9,000 (3M), 3,000 (10M), 1,500 (25M).
- **What size cannot change:** all four choose first moves in the same proportions (e4 60%, d4 22-24%). Common patterns
  are learned by any size; the extra capacity goes to tracking the board late in the game.
- **The 25M model is starting to run out of data.** Its training loss (1.59) is below its validation loss (1.63), a gap the
  smaller models do not show (averaged over the last 5 readings). It has seen each game about 4.6 times.
- Costs were above the $2.50-3 estimate ($3.55 for the three): evaluation and start-up time were not in it, and they
  dominate the small models. The 10M figure includes its one-time data preparation.

Next: Stage 2, part two: vary the data. Either the 10M model on fractions of the data (to see overfitting), or more months
for the 25M model (to see whether more data closes its gap).

## 2026-12-17: A closer look at the Stage 1 model

`scripts/explore.py runs/base_10m/last.pt`, on the laptop CPU (9 seconds).

- **Openings:** first move e4 60%, d4 24%, Nf3 4%. After 1. e4: e5 39%, c5 19%, e6 12%. It has learned what people play.
- **Games of random moves:** positions no human game reaches. Its top move is still legal 98.4% of the time (100% in
  plies 0-19, 96.6% in plies 60-80), so it tracks the board from the moves and is not recalling games.
- **Playing itself** (200 games, each move drawn from its own probabilities): 1.21% of moves were illegal. Over a game
  that adds up: 108 games hit an illegal move, 76 stopped mid-game as resigned games do, and 16 reached checkmate.
  A real player would need a rule check on top.

Not measured yet: how *well* it plays. That needs puzzles or an engine (Stage 4).

## 2026-12-16: Stage 1, pre-training: done

`configs/base_10m.json`: 11.4M parameters, trained on all of 2016-01 and validated on the first 100,000 games of 2016-02.
23,000 steps of 65,536 tokens (1.5B tokens), on an A100 40 GB with a 75-minute limit. Runs detached on Modal.
Snapshots are kept at steps 1, 2, 4, 8, ... to study what is learned when.

Data: 4,770,357 games read (matches Lichess's count), none unparseable, 4,690,172 kept, 327.5M tokens, so about 4.6 passes.
Cost: $1.59 in all. Data preparation took about 25 minutes, mostly a slow download; it is saved on the volume.

| Step | Validation loss | Top move legal | Legal, plies 40-79 | Legal, plies 80+ | Matches human move |
|---|---|---|---|---|---|
| 0 | 7.66 | 1.2% | 0.9% | 0.6% | 0.1% |
| 64 | 6.09 | 29.9% | 14.0% | 4.4% | 7.9% |
| 512 | 3.14 | 82.7% | 70.5% | 65.4% | 25.7% |
| 2,000 | 2.25 | 94.1% | 90.0% | 84.1% | 36.0% |
| 5,000 | 1.98 | 97.2% | 95.4% | 91.1% | 40.6% |
| 10,000 | 1.85 | 98.2% | 97.3% | 93.9% | 43.6% |
| 23,000 | **1.72** | **99.2%** | **98.7%** | **97.3%** | **46.7%** |

Legality is measured on 500 validation games. Validation loss was still falling slowly at the end, and the last training
batch (1.70) was close to it, so there is no sign of overfitting. The test month (2016-03) has not been touched.

Next: Stage 2, scaling. Train 1M, 3M and 25M models on the same data with the same settings (sizes in `configs/sizes.json`;
copy `configs/base_10m.json` and change only the model), and plot loss against size. Roughly $3 at the measured speeds.
Then vary the data size.

The detached path was checked first with `configs/pipeline_check.json` (same model and GPU, 300 steps): 1.05M tokens/s,
validation loss 3.56, top move legal 77.6%.

Problem: downloads from the Modal volume to the laptop hung. The likely cause was the laptop's own firewall (Little Snitch)
holding the connections until they were approved; downloads worked again afterwards. Training reads and writes the volume
inside Modal and was not affected. `status` now reads metrics inside Modal, and `download` gives up with a message
instead of hanging.

## 2026-12-16: Stage 0, smoke test: passed

Data: 2013-01. 121,332 games read (matches Lichess's count), none unparseable, 2,080 dropped as too short,
119,252 kept, 8.4M tokens. The last 2% of games are the validation set.

**Can it memorize one batch?** (`configs/overfit.json`, A10) Yes: training loss 7.6 -> 0.008. Validation loss
*rose* from 7.6 to 12.0 at the same time: memorizing is not learning.

**Does it learn, and does resuming work?** (`configs/smoke.json`, 1.04M parameters, A10) Paused at step 500 and
resumed in a new container to step 1,000 (33M tokens, about 4 passes over the data).

| Step | Validation loss | Top move legal | Legal, first 10 plies | Legal, plies 40-79 | Matches human move |
|---|---|---|---|---|---|
| 0 | 7.61 | 0.1% | 0.1% | 0.1% | 0.0% |
| 100 | 5.72 | 27.3% | 76.8% | 18.6% | 7.0% |
| 500 | 3.96 | 69.7% | 99.4% | 51.9% | 19.4% |
| 1000 | 3.62 | 76.1% | 99.7% | 60.5% | 21.9% |

A random legal move matches the human 6.6% of the time. The starting loss is what pure guessing over 1,970 tokens
should give (ln 1970 = 7.59). Openings are learned first; later positions, which rarely repeat, are much harder.

**Speed** (random tokens, compiled, batch 64 x 512), and GPU cost per billion training tokens:

| GPU | 1M | 3M | 10M | 25M |
|---|---|---|---|---|
| L4 | $0.15 | $0.36 | $0.86 | $1.64 |
| A10 | $0.14 | $0.32 | $0.73 | $1.39 |
| A100 40 GB | $0.15 | $0.30 | $0.60 | $1.12 |
| H100 | $0.18 | $0.32 | $0.58 | $1.03 |

Bigger GPUs are no more expensive per token for the larger models, and finish sooner. The 10M model does 1.0M tokens/s
on an A100 and 2.0M on an H100.

Next: Stage 1.

## 2026-12-16: Project set up

- Chose chess over MovieLens: the original plan continued training an existing
  model, and we want to see a base model trained from scratch.
- Chose Modal over training on the laptop.
- Next: Stage 0.
