# Plan

**Question.** How much of a model's score on a tabular dataset is real?

**Output.** One comparison: score as given against score after the accepted fixes, with intervals, a
trivial baseline, and the share of the change due to each problem.

## Method, decided up front
- One default model (boosted trees); linear and random forest as options. The same folds code runs before and after.
- *Leaks*: flag a column that alone predicts the target about as well as, or better than, all the other
  columns together. Fix: leave it out. Wording stays "suspected".
- *Duplicates*: estimate how many copies coincidence would produce, so coarse data is not blamed. Fix: copies
  stay on one side of every split, and each distinct row counts once. No distinct row leaves the test set.
- *Label errors*: confident learning on out-of-fold predictions. Fix: suspects are left out of training only.
  Test labels are never edited, because dropping rows the model gets wrong raises the score by construction.
- *Drift*: a classifier that tries to tell train from test, plus per-column tests. Fix (opt-in): drop a column.
- Contributions are Shapley values over the kinds of fix, so they do not depend on the order.

## Evidence
1. Tune thresholds on `TUNE`, freeze them, then plant problems in `REPORT` at several rates and seeds.
2. Report detection and false alarms, including on untouched real data and on synthetic data known to be clean.
3. Score recovery: does the fixed score land near the score measured before the damage? Compare with naive cleaning.
4. Run all of `FAMOUS`, check notable findings by hand, credit prior work.

The lists are in `experiments/datasets.py`, committed before any result was seen.

## Demo
The same wheel in Pyodide in a web worker, with every file served from the demo folder and a content security
policy that blocks other hosts. Plain JS, no build step.

## Steps
1. Package, CLI, tests. 2. Tuning. 3. Planted runs. 4. Famous datasets. 5. Demo and browser tests. 6. Write-up.
