# How much of your score is real?

A model's test score can be high because the model is good, or because the data is broken: a column gives the answer
away, the same row sits in training and test, labels are wrong, or the test data comes from somewhere else. Dataset
doctor estimates how much of a score survives when those problems are dealt with, and shows the evidence so a person
can disagree.

## Main results

- **Red wine quality: R² falls from 0.446 to 0.329** once copied rows are removed; white wine falls from 0.467 to 0.356.
- **Heart disease (comprehensive, 1,190 rows): accuracy falls from 92.6% to 86.3%.** 272 rows are copies.
- With a leak, 20% copies and 5% wrong labels planted in 11 datasets the tool was not tuned on, the score as given was
  off by a median of 0.157. After the tool's own suggested fixes it was off by 0.022.
- **It also fails.** On Iris its suggestions are wrong and would cut accuracy from 94.5% to 70.8%. It caught 50% of
  planted leaks that added 5 points or more. It cannot see copies in tables with few distinct values.

## Method

Each dataset is scored twice with the same model (scikit-learn's boosted trees by default) and the same splits:
repeated 5-fold cross-validation, or training file against test file. A trivial baseline is always shown.

| Check | A finding means | Accepting it does |
|---|---|---|
| Leakage | One column alone predicts the target better than all other columns together; or the target is an exact sum of columns; or the column numbers the rows | Leaves the column out |
| Copies | Rows match exactly, match except in one column, or are far closer than neighbours should be, *and* coincidence is unlikely | Keeps one copy, so no row is scored by a model that saw its twin |
| Labels | Confident learning (Northcutt, Jiang and Chuang, 2021) on out-of-fold predictions averaged over three kinds of model | Leaves the row out of **training only** |
| Drift | A classifier can tell training rows from test rows | Nothing by default; columns can be dropped |

**Coincidence.** Identical rows are normal when there are few possible values. A tree-shaped model of how the columns
depend on each other (Chow and Liu, 1968) estimates how many copies chance would give. Only groups it cannot
explain are suggested, with false discoveries controlled at 1%.

**Cleaning must not inflate the score.** Label suspects are rows the model gets wrong, so deleting them from the test
set raises the score even if every label is right. The tool never does that. A smaller effect remains: suspects
picked using all the labels make training agree with the labels it is scored on. So each fold's suspects are chosen again
by models that never saw that fold. On the tuning datasets with 10% of labels flipped, compared with a holdout
the tool never saw:

| Way of measuring the gain (classification) | Reported gain, points |
|---|---|
| True gain on the holdout | 1.1 |
| This tool | 1.2 |
| Suspects picked once from all rows | 1.7 |
| Suspects dropped from the test rows too | 6.3 |

**Contributions** are Shapley values over the kinds of fix. **Intervals** are bootstrap intervals over rows; they leave
out the effect of drawing a different training set, and are too narrow (see below).

## Does it work?

Problems were planted at several rates, with 5 seeds, in 13 datasets that played no part in choosing thresholds. Thresholds
were tuned on 13 others and frozen. Full tables: [`results/planted_report.txt`](results/planted_report.txt) and
[`results/details.txt`](results/details.txt).

| Planted problem | Found | False alarms |
|---|---|---|
| Exact copies, 1% to 20% of rows | 85% (100% in 11 datasets, 0 to 2% in the other two) | under 0.1% of rows |
| Copies with every number shifted by 1% of its spread | 81% to 90% | 0.1% of rows or fewer |
| Copies with one cell changed | 84% to 85% | 0.1% of rows or fewer |
| Exact copy of the target | 100% | 1 legitimate column in 13 datasets |
| Leaks that add 15 points or more | 78% | |
| Leaks that add 5 points or more | 50% | |
| Wrong classes, 5% of rows | 59%, and 85% of flagged rows were wrong | 0.7% of rows |
| Wrong numbers (regression), 5% of rows | 6%, and 88% of flagged rows were wrong | under 0.1% of rows |
| Drift of 0.1 / 0.25 / 0.5 standard deviations in 20% of columns | 74% / 94% / 97% | none in 65 undamaged splits |

**On untouched data** three columns were flagged. Two are genuine: an `ID` that numbers rows sorted by class in MAGIC, and a
phone number in churn. One is a false alarm: `health` in nursery, a real feature. On synthetic data known to be clean, no
copies were flagged, about 1% of class labels were, and in 2 regression sets a legitimate strong column was flagged in 3 of 10 runs.

**Score recovery.** Eleven datasets were damaged with a leak (10% noise), 20% copies and 5% wrong labels, 3 seeds each. The truth is the
score on a large holdout of a model trained without the leak and copies.

| | Truth | As given | Tool's fixes | Fixes, also dropping suspects from the test |
|---|---|---|---|---|
| Classification accuracy (8 datasets) | 0.797 | 0.948 | 0.785 | 0.796 |
| Regression R² (3 datasets) | 0.701 | 0.987 | 0.710 | 0.733 |
| Median distance from the truth, all | | 0.157 | 0.022 | 0.038 |

The classification average hides two opposite errors: nursery lands 0.37 too low, because the tool also drops `health`, and
cmc 0.11 too high, because it takes copies for coincidence. The 95% interval covered the truth in only
33% of the damaged classification runs and 71% of the undamaged ones, so read it as a lower limit on the uncertainty.

### Where each check fails

- **Leakage.** When the other columns already predict well, a leak adds little and does not stand out: in optdigits, pendigits, satimage and
  steel-plates the planted leak was never ticked, and the fixed score stayed 0.01 to 0.08 too high. When one
  honest column dominates, it looks like a leak. Numbers alone cannot separate the two, so the tool also lists the three strongest columns for a person to judge.
- **Copies.** In nursery and cmc, with a handful of values per column, real copies look like coincidence and are missed.
- **Labels.** Hard rows look like wrong labels. With 2% planted errors, 36% of flagged rows were fine. Regression targets are mostly missed.
- **Drift.** Small shifts are missed when columns are few and noisy.
- **Not checked at all:** several rows from the same person or place, and random splits of data ordered in time.

## 24 well-known datasets

The list was fixed before any result was seen, and all are shown. "Tool" applies the tool's own suggestions. "After review" applies
only the leaks and copies I judged real; the reason for each is in
[`experiments/review.py`](experiments/review.py). Label findings are left out there, since I had nothing independent to check them against.
Contributions are for the reviewed score: points for accuracy, raw units for AUC and R².

| Dataset | Rows | Metric | Baseline | As given | Tool | After review | Leaks | Copies |
|---|---|---|---|---|---|---|---|---|
| titanic | 1,309 | accuracy | 61.8% | 96.9% (96.0% to 97.8%) | 81.5% | 80.0% (77.8% to 82.1%) | −16.9 |  |
| adult | 48,842 | ROC AUC | 0.500 | 0.919 (0.910 to 0.929) | 0.918 | 0.918 (0.909 to 0.928) |  | −0.001 |
| iris | 150 | accuracy | 33.3% | 94.5% (90.1% to 98.6%) | 70.8% | 94.7% (90.5% to 98.6%) |  | +0.2 |
| mushroom | 8,124 | accuracy | 51.8% | 100.0% (100.0% to 100.0%) | 100.0% | 100.0% (100.0% to 100.0%) |  |  |
| breast-cancer-wisconsin-original | 699 | accuracy | 65.5% | 96.3% (94.7% to 97.9%) | 96.4% | 95.9% (94.3% to 97.4%) | −0.5 | +0.1 |
| breast-cancer-wisconsin-diagnostic | 569 | accuracy | 62.7% | 96.3% (94.4% to 97.9%) | 96.4% | 96.7% (94.9% to 98.2%) | +0.4 |  |
| pima-diabetes | 768 | accuracy | 65.1% | 74.6% (71.2% to 78.0%) | 75.2% | 74.6% (71.2% to 78.0%) |  |  |
| heart-disease-cleveland | 303 | accuracy | 54.1% | 80.7% (75.9% to 85.2%) | 80.6% | 80.7% (75.9% to 85.1%) |  |  |
| heart-disease-comprehensive | 1,190 | accuracy | 52.9% | 92.6% (90.7% to 94.7%) | 87.3% | 86.3% (84.1% to 88.5%) |  | −6.3 |
| wine-quality-red | 1,599 | R² | 0.000 | 0.446 (0.391 to 0.493) | 0.340 | 0.329 (0.269 to 0.382) |  | −0.117 |
| wine-quality-white | 4,898 | R² | 0.000 | 0.467 (0.439 to 0.493) | 0.353 | 0.356 (0.330 to 0.382) |  | −0.111 |
| bank-marketing | 45,211 | ROC AUC | 0.500 | 0.917 (0.909 to 0.924) | 0.918 | 0.775 (0.759 to 0.792) | −0.142 | 0.000 |
| german-credit | 1,000 | accuracy | 70.0% | 76.2% (73.2% to 79.2%) | 77.3% | 76.2% (73.4% to 78.9%) |  |  |
| spambase | 4,601 | accuracy | 60.6% | 95.7% (95.0% to 96.4%) | 94.9% | 95.0% (94.3% to 95.6%) |  | −0.7 |
| covertype | 581,012 | accuracy | 48.8% | 75.2% (74.2% to 76.2%) | 75.4% | 75.2% (74.2% to 76.2%) |  |  |
| bike-sharing-hourly | 17,379 | R² | 0.000 | 0.999 (0.999 to 0.999) | 0.943 | 0.946 (0.941 to 0.950) | −0.054 |  |
| credit-default-taiwan | 30,000 | ROC AUC | 0.500 | 0.774 (0.762 to 0.785) | 0.782 | 0.776 (0.764 to 0.788) | +0.002 | 0.000 |
| credit-card-fraud | 284,807 | ROC AUC | 0.500 | 0.981 (0.972 to 0.988) | 0.979 | 0.978 (0.969 to 0.987) |  | −0.002 |
| kdd-cup-99 | 805,050 | ROC AUC | 0.500 | 0.989 (0.906 to 0.999) | 0.996 | 0.996 (0.993 to 0.998) |  | +0.007 |
| student-performance | 649 | R² | 0.000 | 0.822 (0.769 to 0.865) | 0.829 | 0.247 (0.139 to 0.344) | −0.575 |  |
| concrete-strength | 1,030 | R² | 0.000 | 0.931 (0.916 to 0.943) | 0.929 | 0.929 (0.916 to 0.941) |  | −0.002 |
| abalone | 4,177 | R² | 0.000 | 0.538 (0.514 to 0.567) | 0.538 | 0.538 (0.510 to 0.565) |  |  |
| car-evaluation | 1,728 | accuracy | 70.0% | 99.2% (98.6% to 99.7%) | 99.2% | 99.2% (98.6% to 99.7%) |  |  |
| diamonds | 53,940 | R² | 0.000 | 0.978 (0.976 to 0.980) | 0.978 | 0.978 (0.976 to 0.980) |  | 0.000 |

Reading it:

- **Wine quality.** 240 of 1,599 red and 937 of 4,898 white rows repeat an earlier row. The rating agrees inside every one of the
  220 red and 772 white groups; if ratings were independent, about 75 and 227 would. These are copies, not similar wines. That the
  files contain duplicates is known; I found no source that measures the effect on the score.
- **Heart disease, comprehensive.** Its publishers' page has comments pointing out the 272 copies and that the Statlog part is
  already in the original data [1]. The well-known 1,025-row Kaggle file has the same problem, worse: 723 copies [2]. It is not tested here.
- **Titanic.** 98.1% of people with a lifeboat number survived, against 2.8% of those without. The
  field definitions make this a known leak [3]. The tool ticked `boat` and missed `body`.
- **Bank marketing.** `duration` is the length of the call that ends with the answer. UCI's own notes say to discard it for a realistic model.
  **The tool did not flag it**; it only lists it as the strongest column. Without it AUC falls from 0.917 to 0.775.
- **Bike sharing.** `cnt` is `casual` plus `registered` in every row, as documented. The tool finds the sum. Its near-copies are neighbouring hours, so I rejected them.
- **Student performance.** Without the two earlier grades R² is 0.247 instead of 0.822. UCI's page says that predicting without them is harder but more useful. Whether that is a leak depends on when you predict.
- **KDD Cup 99.** 70.5% of the 10% training file and 75.2% of the test file repeat earlier rows. Tavallaee et al. (2009) reported 78% and 75% for the
  full files and built NSL-KDD in response [4]. Removing copies does not lower AUC here. The bigger gap is drift: cross-validation on the training file
  gives 1.000, the test file 0.989, and a classifier separates the two files with AUC 0.95.
- **Spambase and credit card fraud** have many copies (394 and 1,081) that hardly move the score. Repeated bulk mail is arguably real.
- **Iris.** The tool calls both petal measurements likely leaks. They are not. It does find rows 10, 35 and 38 identical; UCI documents that rows 35 and 38 contain errors.
- **No meaningful change after review:** Adult, mushroom, both breast cancer sets, Pima, heart disease (Cleveland), German credit, covertype, credit default, concrete, abalone, car evaluation, diamonds.

Broader studies measure leakage across many datasets: Roth [5] over 2,047 of them, and Sharma [6], who finds that adding copies of 20% of test rows to
training inflates AUC by 1.5 points on average. The Shapley, bootstrap and confident-learning parts are standard methods; nothing here claims a new one.

## What didn't work

- Boosted trees alone were poor at spotting wrong labels: on the tuning sets 4.3% of rows in untouched data were flagged, against 2.1% for the average of three models at the same threshold.
- The first chance estimate for near-copies let a row's twin vouch for it, so some obvious pairs were missed. It showed up on synthetic data, after thresholds were frozen. I
  fixed the bug, kept the thresholds, and repeated every affected run.
- Sampling 10,000 rows from credit card fraud left about 17 frauds and an AUC of 0.43. Rare classes are now sampled more heavily and weighted back.
- In the first version, KDD's largest groups of identical rows were left out of the modelling sample, which hid the effect being measured. They are now thinned and weighted.

## The demo

The page runs the same package in Pyodide: NumPy, SciPy, pandas and scikit-learn all have WebAssembly builds. It downloads about 40 MB once. Models use up to 2,500 rows
there and 10,000 on the command line, so numbers differ slightly between the two. It also reads whole-number
targets with few values, such as the wine ratings, as categories unless told otherwise; the table above treats them as numbers.

## Sources

1. [Heart disease dataset (comprehensive), IEEE DataPort](https://ieee-dataport.org/open-access/heart-disease-dataset-comprehensive), including its comments
2. [R analysis of the Kaggle heart file](https://rstudio-pubs-static.s3.amazonaws.com/1412507_e8b4835eec964625a0bd9e1ebd6569b8.html)
3. [Titanic field descriptions, NannyML](https://nannyml.readthedocs.io/en/main/datasets/titanic.html)
4. Tavallaee, Bagheri, Lu and Ghorbani, [A detailed analysis of the KDD CUP 99 data set](https://www.ee.torontomu.ca/~bagheri/papers/cisda.pdf), 2009
5. Roth, [Which Leakage Types Matter?](https://arxiv.org/abs/2604.04199), 2026
6. Sharma, [Not All Data Leakage Is Equal](https://arxiv.org/abs/2611.18598), 2026

Dataset sources and licences are in [DATA.md](DATA.md).
