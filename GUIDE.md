# What it takes to train a domain-specific model

A way to decide, before spending anything, whether a domain can be trained on, what data it needs, and which kind of
model fits. The evidence comes from this lab's chess runs ([LOG.md](LOG.md)); the reasoning about other domains is
general knowledge, not something this lab tested.

## Start with one sentence

Write down: **"Given ___, predict ___, and I will know it was right when ___."**

For chess: given the moves so far, predict the next move, and I will know it was right when it is legal and matches
what a strong player did. If you cannot fill in all three blanks, the problem is not ready to train on, whatever the
data looks like. The third blank is the one most often missing.

## Seven requirements

Chess had all seven, which is why a $2 run worked. Most domains lack at least one. Each missing one has a usual remedy.

| # | Requirement | Ask | In chess | If it is missing |
|---|---|---|---|---|
| 1 | Free labels | Does the data contain its own answers? | The next move is the label | Pay for labels, or pre-train on unlabeled data and tune on a few labels |
| 2 | Enough data for the model | How many examples per parameter? | 4.7M games for 11M parameters | Use a smaller or simpler model, or start from a model someone else trained |
| 3 | A stable world | Will next year look like the data? | The rules never change | Retrain often, weight recent data, and test only on the most recent period |
| 4 | Objective, cheap scoring | Can a program grade an answer? | Legal or not | Build the grader first; without one you cannot tell progress from luck |
| 5 | A quality signal | Do you know which examples are good? | Player ratings | Train on everything; you get the average, not the best |
| 6 | Fast feedback | How long until you know the outcome? | Immediately | Find an earlier signal that predicts the outcome, and check that it really does |
| 7 | Cheap mistakes | What does a wrong answer cost? | Nothing | Keep a human or a rule check in the loop, and prefer models that can be explained |

Two of these did not hold perfectly even here. Our best model still makes an illegal move 0.7% of the time, which ends
half of its games, so a real product would need a rule check (requirement 7). And "matches the human's move" measures
imitation, not skill (requirement 5): a model trained on average players learns to play like one.

## How much data is enough

What we measured, with every run trained for the same 1.5 billion tokens:

| Model | Training tokens | Tokens per parameter | Times each example is seen | Loss on seen data | Loss on new data | Gap |
|---|---|---|---|---|---|---|
| 11M | 5M | 0.4 | 295 | 0.03 | 11.66 | 11.6 |
| 11M | 20M | 1.8 | 74 | 1.26 | 2.92 | 1.7 |
| 11M | 82M | 7 | 18 | 1.66 | 1.79 | 0.13 |
| 26M | 327M | 12 | 4.6 | 1.59 | 1.63 | 0.04 |
| 11M | 327M | 29 | 4.6 | 1.70 | 1.72 | 0.02 |
| 26M | 859M | 33 | 1.7 | 1.61 | 1.61 | 0.01 |

Reading it:

- Below about 2 tokens per parameter the model memorized, and more training made it worse on new data.
- From about 10 upwards the gap was small, and near 30 it was almost gone.
- The gap, not the loss on seen data, is what to watch. The first row has the best loss on seen data in the whole lab
  and is the worst model.

These thresholds come from one domain and small models. Treat them as a starting guess, and measure the gap yourself.
Noisier domains need more data per parameter, because there is more to memorize and less to learn.

When data is short, there are three honest options: a smaller model, stopping early (the best stopping point for the
second row was a fifth of the way through), or more data. A bigger model is not one of them.

## Which kind of model

| Your data | Reasonable first choice | Why |
|---|---|---|
| A table, thousands of rows, a yes/no or numeric outcome | Regression or gradient-boosted trees | They need far less data, and they can be explained |
| Long sequences, millions of them, the next step is the label | A small transformer from scratch | This lab |
| Text in a specialized area, little of it | Fine-tune or prompt a model already trained on language | It already has what you could not afford to teach |
| Grids over time (weather, images, sensors on a map) | Models built for grids or graphs | The neighbourhood structure is free information |
| Rare outcomes, plus abundant related activity | Pre-train on the activity, tune on the outcomes | The two-phase recipe; Stage 3 here |
| Rules you can already write down exactly | No model: write the rules | A legal-move checker is 100% accurate and free |

A hand-built scoring formula with fixed weights is already a model. The smallest step into training is to keep the
formula and learn its weights from outcomes, then compare with the hand-set version on later data.

## The recipe

The order mattered more than any single setting.

1. **Baseline first.** The simplest thing that could work: a random legal move here (6.5% match), the current system
   in a business. A trained model that does not beat it is not worth deploying.
2. **Split by time, not at random.** Train on the past, choose settings on a later period, and keep the latest period
   untouched for the final number. Random splits leak the future.
3. **Prove the pipeline on a tiny case.** Memorize one batch. If the model cannot, there is a bug. Ours could, and its
   loss on new data rose while it did: the first lesson that memorizing is not learning.
4. **Measure speed and cost before the real run.** A two-minute benchmark priced every later run.
5. **Start small and change one thing at a time.** Model size, then data size, each with everything else fixed.
6. **Track loss on seen and new data separately**, and ability on cases unlike the training data. Our models were also
   tested on games of random moves, which no memorized game could help with.
7. **Then specialize.** Pre-train on everything, post-train on the best examples.
8. **Touch the test set once.**

## Four domains against the checklist

| Requirement | Chess | Weather | Market prices | Rare-event risk scoring |
|---|---|---|---|---|
| Free labels | Yes | Yes: tomorrow's weather | Yes: tomorrow's price | No: outcomes are rare |
| Enough data | Yes | Yes: decades of global records | Many rows, little signal in them | Usually not |
| Stable world | Yes | Mostly: physics is fixed, climate drifts | No: patterns vanish once traded on | Partly: what is being insured or lent on changes |
| Objective scoring | Yes | Yes | Yes, but easy to fool yourself | Yes, slowly |
| Quality signal | Ratings | Measurements are the truth | None: no one is reliably "strong" | Expert judgments, which may be biased |
| Fast feedback | Instant | Days | Days | Months to years |
| Cheap mistakes | Yes | In a forecast, yes | No | No |
| **Verdict** | Ideal | Trains well; a full-size model needs large compute | Hard: expect to learn how volatile prices are, not their direction | Use simple models on tables; the recipe fits only if related activity data is abundant |

Notes on each:

- **Weather** is the closest cousin to chess. Learned forecasting models now compete with traditional physics-based
  systems. Coarse versions of the global records are small enough for a lab like this one.
- **Market prices** fail on stability: the world reacts to predictions. A backtest is the first row of the data table
  in disguise, an excellent score on the past, and it is harder to notice because the test period is short and noisy.
- **Rare-event risk scoring** (credit, insurance, fraud) fails on labels and feedback. Count outcomes, not rows: a
  common rule of thumb is 10 to 20 observed outcomes per input being weighted. Two further traps: you only see outcomes
  for the cases you accepted, and a model trained on past expert decisions learns to copy the expert, not to be right.

## What does not train well

- **Too few examples of the thing that matters.** A million rows with twelve bad outcomes is twelve examples.
- **A target that reacts to being predicted.** Markets, adversaries, anything gamed.
- **No way to grade an answer.** If people disagree about what "good" is, the model learns the disagreement.
- **Answers that arrive years later.** By then the world that produced the data has changed.
- **Things already known exactly.** Rules, arithmetic, lookups. Compute them.

## Worksheet

Answer these before writing code. A "no" is not a stop; it names the work to do first.

1. Given what, predict what, and how will I know it was right?
2. What is one example, and how many do I have? How many contain the outcome I care about?
3. Does each example carry its own answer, or must someone label it?
4. What dates does the data cover, and what will I hold back as the latest period?
5. What is the simplest baseline, and what does it score?
6. Can a program grade an answer? How long after the prediction?
7. Do I know which examples are high quality?
8. Has the world changed during the data, and will it react to my predictions?
9. What does one wrong answer cost, and who has to be able to explain it?
10. Given the answers, which row of "Which kind of model" am I in?
