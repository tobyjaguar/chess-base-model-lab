# Lab log

Newest first. For each run: config, GPU, time, cost, result, and what we learned.

## 2026-12-16: Stage 1, pre-training: started 23:44 UTC

`configs/base_10m.json`: 11.4M parameters, trained on all of 2016-01 and validated on the first 100,000 games of 2016-02.
23,000 steps of 65,536 tokens (1.5B tokens), on an A100 40 GB with a 75-minute limit. Runs detached on Modal.
Snapshots are kept at steps 1, 2, 4, 8, ... to study what is learned when. Results to follow.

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
