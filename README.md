# Chess base model lab

An educational lab: train a small transformer **from random weights** on chess
games, then post-train it, to see how a base model is actually made.

The model is never told the rules. It only sees sequences of moves and learns to
predict the next one, so the share of its moves that are legal shows how much of
the game it has picked up.

- [PLAN.md](PLAN.md): stages, data, splits, evaluation, and budget
- [LOG.md](LOG.md): what was run, what happened, what it cost
- [outline.txt](outline.txt): the original outline, based on Netflix GenRec, that this plan adapts

**Status:** planning complete, no training code yet.

## Data

Games and puzzles come from the [Lichess open database](https://database.lichess.org/),
released under CC0. Data and checkpoints are not stored in this repo.
