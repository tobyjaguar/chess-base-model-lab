# Chess base model lab

An educational lab: train a small transformer **from random weights** on chess
games, then post-train it, to see how a base model is actually made.

The model is never told the rules. It only sees sequences of moves and learns to
predict the next one, so the share of its moves that are legal shows how much of
the game it has picked up.

- [GUIDE.md](GUIDE.md): what it takes to train a domain-specific model, and when it will not work
- [PLAN.md](PLAN.md): stages, data, splits, evaluation, and budget
- [LOG.md](LOG.md): what was run, what happened, what it cost
- [outline.txt](outline.txt): the original outline, based on Netflix GenRec, that this plan adapts

**Status:** Stages 1 and 2 are done. Models from 1M to 26M parameters, each trained from random weights for $0.60 to $2.79,
pick a legal move 90.7% to 99.7% of the time. Shrinking the data shows memorization; adding data removes it. Next is
Stage 3, post-training. See the [log](LOG.md).

## Running it

Put `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in `.env` (gitignored), then:

```
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
.venv/bin/python -m pytest
scripts/modal.sh run modal_app.py::prepare --month 2013-01
scripts/modal.sh run --detach modal_app.py::train --config configs/smoke.json
scripts/modal.sh run modal_app.py::status --name smoke
scripts/modal.sh run modal_app.py::download --name smoke
```

Code: `chesslab/` (tokenizer, data, model, training, evaluation), `modal_app.py` (the Modal jobs), `configs/` (one per run).

## Data

Games and puzzles come from the [Lichess open database](https://database.lichess.org/),
released under CC0. Data and checkpoints are not stored in this repo.
