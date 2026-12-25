"""Examine a dataset, then score it as given and after the accepted fixes."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from . import checks
from .checks import Thresholds
from .modeling import (LOWER_IS_BETTER, METRICS, MODELS, Encoded, default_metric, fit_predict, make_folds, metric_batch,
                       oof, strata_of)
from .table import DoctorError, Table, from_frame

KINDS = {"leakage": "Target leakage", "duplicate": "Duplicate rows", "label": "Label errors", "drift": "Train/test drift"}
MIN_ROWS = 40


@dataclass
class Options:
    task: str | None = None  # classification, regression, or None to infer
    metric: str | None = None
    model: str = "boosting"
    seed: int = 0
    max_model_rows: int = 10_000  # rows used for modelling; duplicates are searched in all rows
    max_near_rows: int = 20_000  # distinct rows compared for shifted copies
    repeats: int | None = None
    boot: int = 400
    checks: tuple = tuple(KINDS)  # which checks to run
    thresholds: Thresholds = field(default_factory=Thresholds)


@dataclass
class Finding:
    id: str
    kind: str
    sub: str
    level: str  # strong, likely, possible, info
    title: str
    why: str
    rows: list[int] = field(default_factory=list)  # positions in Examination.data
    columns: list[str] = field(default_factory=list)
    default: bool = False  # ticked at the start
    actionable: bool = True
    strength: float = 0.0
    extra: dict = field(default_factory=dict)


def infer_task(s: pd.Series) -> str:
    if s.dtype == object:
        return "classification"
    v = s.dropna().to_numpy()
    k = len(np.unique(v))
    whole = np.all(v == np.round(v))
    return "regression" if (not whole and k > 10) or k > 15 else "classification"


def pct(x):
    return f"{100 * x:.0f}%" if x < 0.995 or x >= 1 else f"{100 * x:.1f}%"


def _odds(p):
    return "less than 1 in a million" if p < 1e-6 else f"about 1 in {max(1, round(1 / p)):,}" if p < 0.5 else "likely"


class Examination:
    """Runs the checks on construction; call score() with any set of accepted finding ids."""

    def __init__(self, train: Table | pd.DataFrame, target: str, test: Table | pd.DataFrame | None = None,
                 options: Options | None = None, progress=None):
        self.opt = options or Options()
        self.say = progress or (lambda message, share: None)
        train = from_frame(train) if isinstance(train, pd.DataFrame) else train
        test = from_frame(test) if isinstance(test, pd.DataFrame) else test
        self.target = target
        self.notes = list(train.notes)
        self._cache = {}
        self._prepare(train, test)
        self.findings: list[Finding] = []
        self._run_checks()
        self.by_id = {f.id: f for f in self.findings}

    # ------------------------------------------------------------ set-up

    def _prepare(self, train, test):
        t = self.target
        if t not in train.data.columns:
            raise DoctorError(f"There is no column called '{t}'. Columns: {', '.join(train.data.columns[:30])}")
        self.train_table, self.test_table = train, test
        if test is not None:
            self.notes += [f"Test file: {m}" for m in test.notes]
            if t not in test.data.columns:
                raise DoctorError(f"The test file has no '{t}' column, so it cannot be scored.")
            missing = [c for c in train.data.columns if c not in test.data.columns]
            extra = [c for c in test.data.columns if c not in train.data.columns]
            if missing or extra:
                self.notes.append(f"Only columns in both files are used. Ignored: {', '.join((missing + extra)[:10])}")
            cols = [c for c in train.data.columns if c in test.data.columns]
            a, b = train.data[cols].copy(), test.data[cols].copy()
            for c in cols:  # a column is numeric only if it is numeric in both files
                if (a[c].dtype == object) != (b[c].dtype == object):
                    a[c] = train.text[c].where(train.data[c].notna(), np.nan).astype(object)
                    b[c] = test.text[c].where(test.data[c].notna(), np.nan).astype(object)
            data = pd.concat([a, b], ignore_index=True)
            is_test = np.r_[np.zeros(len(a), bool), np.ones(len(b), bool)]
            pos = np.r_[np.arange(len(a)), np.arange(len(b))]
            nums = np.r_[train.row_numbers, test.row_numbers]
        else:
            data, is_test = train.data, np.zeros(len(train.data), bool)
            pos, nums = np.arange(len(data)), train.row_numbers
        have = data[t].notna().to_numpy()
        if not have.all():
            self.notes.append(f"Dropped {int((~have).sum())} row(s) with no target value.")
        self.data = data[have].reset_index(drop=True)
        self.is_test, self.pos, self.row_numbers = is_test[have], pos[have], nums[have]
        self.has_test = test is not None
        n_train = int((~self.is_test).sum())
        if n_train < MIN_ROWS or (self.has_test and self.is_test.sum() < 20):
            raise DoctorError(f"Too few rows to say anything useful: at least {MIN_ROWS} rows with a target value are "
                              "needed (and 20 in a test file).")
        s = self.data[t]
        task = self.opt.task or infer_task(s)
        if task == "regression" and s.dtype == object:
            raise DoctorError(f"'{t}' is not numeric, so it cannot be used for regression.")
        self.task = task
        if task == "classification":
            lab = s if s.dtype == object else s.map(lambda v: f"{v:g}")
            tr = lab[~self.is_test]
            counts = tr.value_counts()
            if len(counts) < 2:
                raise DoctorError(f"'{t}' has only one value, so there is nothing to predict.")
            if len(counts) > 50:
                raise DoctorError(f"'{t}' has {len(counts)} different values. Choose a column with at most 50 classes"
                                  + (", or treat it as a number." if s.dtype != object else "."))
            self.classes = sorted(set(lab), key=lambda c: (0, float(c), "") if _num(c) else (1, 0.0, c))
            if len(self.classes) == 2 and counts.reindex(self.classes).fillna(0).iloc[1] > counts.reindex(self.classes).fillna(0).iloc[0]:
                pass  # class order does not affect any metric used here
            code = {c: i for i, c in enumerate(self.classes)}
            self.y = lab.map(code).to_numpy(dtype=int)
            self.K = len(self.classes)
            rare = [c for c in self.classes if counts.get(c, 0) < 5]
            if rare:
                self.notes.append(f"Very few training examples of class {', '.join(map(str, rare[:5]))}; "
                                  "scores for such classes are unreliable.")
        else:
            self.classes, self.K = [], 0
            self.y = s.to_numpy(dtype=float)
            if np.ptp(self.y) == 0:
                raise DoctorError(f"'{t}' has only one value, so there is nothing to predict.")
        allowed = METRICS[task]
        m = self.opt.metric
        self.metric = m if m in allowed else default_metric(task, self.y, self.K)
        if m and m not in allowed:
            self.notes.append(f"The metric '{m}' does not fit a {task} target; using {allowed[self.metric]}.")
        feats = [c for c in self.data.columns if c != t]
        const = [c for c in feats if self.data[c].nunique(dropna=False) < 2]
        if const:
            self.notes.append(f"Ignored {len(const)} constant column(s): {', '.join(const[:5])}")
        self.features = [c for c in feats if c not in const]
        if not self.features:
            raise DoctorError("There are no usable feature columns.")
        for c in self.features:
            s = self.data[c]
            if s.dtype == object and s.nunique() > 0.9 * s.notna().sum() and s.notna().sum() > 20:
                self.notes.append(f"{c}: nearly every value is different text, so the model cannot use it.")

    # ------------------------------------------------------------ checks

    def _run_checks(self):
        th, F = self.opt.thresholds, self.findings
        X = self.data[self.features]
        self.say("Looking for duplicate rows", 0.05)
        ids = checks.identifiers(self.data, self.target, len(self.data))
        feats = [c for c in self.features if c not in ids] or self.features
        run = self.opt.checks
        self.dup = (checks.duplicates(X[feats], th, self.opt.seed, max_near=self.opt.max_near_rows) if "duplicate" in run else
                    dict(exact=[], near=[], expected=0.0, near_checked=0, n_unique=len(X)))
        self._duplicate_findings()
        self._sample()
        s = self.sample
        self.enc = Encoded(X.iloc[s].reset_index(drop=True))
        self.ys = self.y[s]
        self.test_s = self.is_test[s]
        n_tr = int((~self.test_s).sum())
        self.repeats = 1 if self.has_test else self.opt.repeats or (5 if n_tr <= 1000 else 3 if n_tr <= 3000 else 2)
        strata = strata_of(self.ys, self.K)
        self.folds = [make_folds(strata, 5, self.opt.seed + r) for r in range(self.repeats)]

        self.say("Checking whether any column gives the target away", 0.15)
        dup_ok = {f.id for f in F if f.default}
        keep = self._keep(dup_ok) & ~self.test_s
        j_ok = np.array([j for j, c in enumerate(self.features) if c not in ids], dtype=int)
        cap = np.flatnonzero(keep)
        if len(cap) > 5000:
            cap = np.sort(np.random.default_rng(self.opt.seed).choice(cap, 5000, replace=False))
        E = self.enc
        leaks, self.alone, parts = [], {}, None
        if len(j_ok) and "leakage" in run:
            leaks, self.alone, parts = checks.leakage(E.X[np.ix_(cap, j_ok)], self.ys[cap], [self.features[j] for j in j_ok],
                                                      E.categorical[j_ok], E.levels[j_ok], self.K, th, self.opt.seed)
        self._leak_findings(ids if "leakage" in run else {}, leaks, parts)

        self.drift = None
        if self.has_test and "drift" in run:
            self.say("Comparing the training and test files", 0.3)
            self.drift = checks.drift(E.X, self.test_s, self.features, E.categorical, E.levels, th, self.opt.seed)
            self._drift_findings()

        if "label" not in run:
            return
        self.say("Looking for labels the data disagrees with", 0.4)
        fixed = {f.id for f in F if f.default}
        self._label_findings(fixed)

    def _sample(self):
        """Sample whole duplicate groups, so the share of copies stays as it is in the full data."""
        n, m = len(self.data), self.opt.max_model_rows
        self.weight, self.thinned = np.ones(min(n, m)), np.ones(min(n, m))
        if n <= m:
            self.sample = np.arange(n)
            return
        rng = np.random.default_rng(self.opt.seed)
        group = self._groups([f for f in self.findings if f.kind == "duplicate"], n)
        size = np.bincount(group)
        rare = np.zeros(len(size), bool)
        if self.K:
            count = np.bincount(self.y, minlength=self.K)
            few = (count * m / n < 200) & (count > 0)
            rare[np.unique(group[few[self.y]])] = True
        # Huge groups are thinned to a few hundred copies; the copies kept carry the weight of the rest.
        cap = max(20, m // 50)
        held = np.minimum(size, cap)
        use = np.ones(n, bool)
        for g in np.flatnonzero(size > cap):
            rows = np.flatnonzero(group == g)
            first = rows[np.lexsort((rows, ~self.is_test[rows]))[:1]]  # a test copy, if there is one, always stays
            use[rows] = False
            use[np.r_[first, rng.choice(np.setdiff1d(rows, first), cap - 1, replace=False)]] = True
        if (size > cap).any():
            self.notes.append(f"{int((size > cap).sum())} group(s) of more than {cap} identical rows were thinned for modelling "
                              "and weighted back up in the scores.")
        # Strata: huge groups come first, since missing one would change the picture; then groups with a rare class,
        # so there is enough to learn from; then the rest.
        huge = size > cap
        # Weights undo this in every score.
        weight = np.zeros(len(size))
        budget = m
        for part, share in ((huge, 0.5), (rare & ~huge, 0.25), (~rare & ~huge, 1.0)):
            ids = rng.permutation(np.flatnonzero(part))
            take = ids[np.cumsum(held[ids]) <= (m * share if share < 1 else budget)]
            if len(take):
                weight[take] = len(ids) / len(take)
                budget -= int(held[take].sum())
        self.sample = np.flatnonzero((weight[group] > 0) & use)
        thinned = (size / held)[group][self.sample]
        w = weight[group][self.sample] * thinned
        self.weight, self.thinned = w / w.mean(), thinned
        self.notes.append(f"Models use a random {len(self.sample):,} of {n:,} rows; the duplicate search used all rows.")
        if rare.any() and not rare.all():
            self.notes.append("Rare classes were sampled more heavily so the model can learn them; scores are weighted back to the "
                              "true class shares.")

    @staticmethod
    def _groups(findings, n):
        a = [r for f in findings for r in f.rows[:-1]]
        b = [r for f in findings for r in f.rows[1:]]
        return checks._components(n, np.array(a, int), np.array(b, int))

    def _keep(self, accepted, rows=None):
        """Of the sampled rows (or the given ones), those left once accepted duplicate groups are reduced to one copy."""
        return self._reduce(accepted, rows)[0]

    def _reduce(self, accepted, rows=None):
        rows = self.sample if rows is None else rows
        fs = [f for f in self.findings if f.kind == "duplicate" and f.id in accepted]
        keep, reduced = np.ones(len(rows), bool), np.zeros(len(rows), bool)
        if fs:
            full = self._groups(fs, len(self.data))
            group, reduced = full[rows], np.bincount(full)[full[rows]] > 1
        if reduced.any():
            pos = np.flatnonzero(reduced)
            # Keep the first copy; a copy in the test file wins, so no distinct row leaves the test set.
            order = pos[np.lexsort((pos, ~self.is_test[rows][pos], group[pos]))]
            firsts = np.r_[True, group[order][1:] != group[order][:-1]]
            keep[order[~firsts]] = False
        return keep, reduced

    def _duplicate_findings(self):
        t = self.data[self.target].to_numpy()
        same_y = (lambda r: len({t[i] for i in r}) == 1)
        for kind in ("exact", "near"):
            for i, g in enumerate(self.dup[kind]):
                r = g["rows"]
                cross = self.has_test and len({bool(self.is_test[k]) for k in r}) == 2
                if kind == "exact":
                    title = f"{len(r)} identical rows"
                    why = (f"Every feature value is the same. Chance of this many copies by coincidence, given how common "
                           f"these values are: {_odds(g['chance'])}.")
                    if g["level"] == "possible":
                        why = ("Every feature value is the same, but these values are common enough that different "
                               "records could coincide. Left unticked.")
                elif g["how"] == "one":
                    title = f"{len(r)} rows identical except for {g['column'] if len(r) == 2 else 'one column at a time'}"
                    why = f"Coincidence would match every other column {_odds(g['chance'])} times."
                else:
                    title = f"{len(r)} rows with almost the same numbers"
                    why = ("Every number differs by less than a quarter of its spread, and the rows are far closer to each other "
                           f"than to their other neighbours. Chance: {_odds(g['chance'])}.")
                if cross:
                    why += " Copies are in both the training and the test file."
                if not same_y(r):
                    why += " The copies disagree on the target." if self.task == "classification" else " Their targets differ."
                self.findings.append(Finding(f"{'D' if kind == 'exact' else 'N'}:{i}", "duplicate", kind, g["level"], title, why,
                                             rows=r, default=g["level"] in ("strong", "likely"), strength=1 - g["chance"],
                                             extra=dict(cross=cross, conflict=not same_y(r), chance=g["chance"])))

    def _leak_findings(self, ids, leaks, parts):
        for c, (level, why) in ids.items():
            if c in self.features:
                self.findings.append(Finding(
                    f"L:{c}", "leakage", "identifier", level, f"{c} looks like a row identifier",
                    f"It is flagged because {why}. An identifier should carry no information about the target; if the file is "
                    "ordered by outcome or date, a model can still exploit it.", columns=[c], default=level == "strong"))
        parts = parts or []
        for c in parts:
            self.findings.append(Finding(
                f"L:{c}", "leakage", "part of the target", "strong", f"{c} may be part of the target",
                f"{self.target} can be calculated exactly from {' and '.join(parts)}. If these are only known once the target "
                "is known, they are leaks.", columns=[c], default=True, strength=1.0))
        what = "the target" if self.K else "the variation in the target"
        for k in leaks:
            c = k["column"]
            if c in parts:
                continue
            why = (f"On its own it explains {pct(k['alone'])} of {what}; all other columns together explain "
                   f"{pct(k['rest'])}. ")
            if k["blank"] > 0.5 * k["alone"]:
                why += "Just whether it is filled in gives most of this away, which often means it is recorded after the outcome. "
            why += "It could also be a legitimately strong feature: ask whether its value is known before the outcome."
            self.findings.append(Finding(f"L:{c}", "leakage", "strong column", k["level"], f"{c} may give the target away", why,
                                         columns=[c], default=k["level"] in ("strong", "likely"), strength=k["alone"], extra=k))

        # Weaker leaks cannot be told from good features by numbers alone, so always name the strongest columns.
        for c, v in sorted(self.alone.items(), key=lambda kv: -kv[1])[:3]:
            if v >= 0.05 and not any(f.kind == "leakage" and c in f.columns for f in self.findings):
                self.findings.append(Finding(
                    f"L:{c}", "leakage", "strongest column", "info", f"{c} is one of the strongest columns",
                    f"On its own it explains {pct(v)} of {what}. Nothing about it looks wrong. If its value is only known after "
                    "the outcome, tick it to see the score without it.", columns=[c], strength=v))

    def _drift_findings(self):
        d = self.drift
        if d["differs"]:
            self.findings.append(Finding(
                "S:*", "drift", "overall", "info", "The test file does not look like the training file",
                f"A classifier tells the two apart with ROC AUC {d['auc']:.2f} (0.50 means no difference). A score from "
                "cross-validation on the training file will not carry over to the test file unchanged.",
                actionable=False, strength=d["auc"]))
        for k in d["columns"]:
            self.findings.append(Finding(
                f"S:{k['column']}", "drift", "column", "strong" if k["auc"] >= 0.75 else "likely",
                f"{k['column']} has shifted",
                f"This column alone separates training from test rows with ROC AUC {k['auc']:.2f}. Tick it to see the test score "
                "without it. Drift is not an error in itself, so it is not ticked for you.",
                columns=[k["column"]], strength=k["auc"], extra=k))

    def _label_findings(self, fixed):
        spec = self._spec(fixed)
        # With a test file, only training labels are examined.
        self.label_cols = spec["cols"]
        fold = make_folds(strata_of(self.ys, self.K), 5, self.opt.seed + 50)
        P = self._label_model(fold, spec["keep"] & ~self.test_s)
        self.label_P = P
        self.label_level = {}
        for i, level, strength, sug in checks.label_errors(self.ys, P, self.K, self.opt.thresholds):
            row = int(self.sample[i])
            self.label_level[i] = level
            if self.K:
                p = P[i]
                title = f"Row {self.row_numbers[row]:,}: labelled {self.classes[self.ys[i]]}, looks like {self.classes[sug]}"
                why = (f"Models that never saw this row give its own label {pct(p[self.ys[i]])} and "
                       f"'{self.classes[sug]}' {pct(p[sug])}. It may be mislabelled, or just unusual.")
                sug_out = self.classes[sug]
            else:
                title = f"Row {self.row_numbers[row]:,}: {self.target} is {self.ys[i]:.4g}, expected about {sug:.4g}"
                why = (f"The miss is {strength:.1f} times the usual spread for similar rows. It may be a wrong value, or just "
                       "unusual.")
                sug_out = float(sug)
            self.findings.append(Finding(f"Y:{row}", "label", "label", level, title, why, rows=[row],
                                         default=level == "likely", strength=strength,
                                         extra=dict(given=self._label(self.ys[i]), suggested=sug_out)))

    def _label_model(self, fold, keep, train_ok=None):
        """Average of three different kinds of model: fewer hard rows are mistaken for errors (experiments/tune_labels.py)."""
        E, c = self.enc, self.label_cols
        return np.mean([oof(E.X[:, c], self.ys, E.categorical[c], E.levels[c], self.K, fold, m, self.opt.seed, keep=keep,
                            train_ok=train_ok) for m in MODELS], axis=0)

    def _suspects_without(self, r):
        """For each fold f of repeat r: rows still suspect to models that never saw f, as {f: {row: level}}.

        Suspects found with the help of fold f's labels would make training agree with the very labels it is scored
        on, which inflates the score (experiments/label_bias.py). One model per pair of folds covers every case.
        """
        key = ("nested", r)
        if key not in self._cache:
            fold, everyone = self.folds[r], self._keep(self.defaults())
            P = {}
            for f in range(5):
                for g in range(f):
                    both = np.where((fold == f) | (fold == g), 0, 1)
                    P[f, g] = P[g, f] = self._label_model_once(both, everyone)
            out = {}
            for f in range(5):
                Q = np.full((len(self.ys), self.K) if self.K else len(self.ys), np.nan)
                for g in range(5):
                    if g != f:
                        Q[fold == g] = P[f, g][fold == g]
                out[f] = {i: lv for i, lv, _, _ in checks.label_errors(self.ys, Q, self.K, self.opt.thresholds)}
            self._cache[key] = out
        return self._cache[key]

    def _label_model_once(self, both, keep):
        E, c = self.enc, self.label_cols
        te, tr = keep & (both == 0), keep & (both == 1)
        P = np.full((len(self.ys), self.K) if self.K else len(self.ys), np.nan)
        P[te] = np.mean([fit_predict(E.X[np.ix_(tr, c)], self.ys[tr], E.X[np.ix_(te, c)], E.categorical[c], E.levels[c],
                                     self.K, m, self.opt.seed) for m in MODELS], axis=0)
        return P

    def _label(self, v):
        return self.classes[v] if self.K else float(v)

    # ------------------------------------------------------------ scoring

    def defaults(self) -> set[str]:
        return {f.id for f in self.findings if f.default}

    def _spec(self, accepted):
        drop = {f.columns[0] for f in self.findings if f.id in accepted and f.kind in ("leakage", "drift") and f.actionable}
        cols = np.array([j for j, c in enumerate(self.features) if c not in drop], dtype=int)
        bad = np.zeros(len(self.data), bool)
        for f in self.findings:
            if f.kind == "label" and f.id in accepted:
                bad[f.rows[0]] = True
        keep, reduced = self._reduce(accepted)
        # w: 1 for a scored row, 0 for a removed copy; the copy that stays gives up the weight of the ones it stood for.
        return dict(cols=cols, keep=keep, train_ok=~bad[self.sample], w=keep / np.where(reduced, self.thinned, 1.0))

    def _predict(self, spec, r):
        key = (spec["cols"].tobytes(), np.packbits(spec["keep"]).tobytes(), np.packbits(spec["train_ok"]).tobytes(), r)
        if key not in self._cache:
            E, c = self.enc, spec["cols"]
            X, cat, lev = E.X[:, c], E.categorical[c], E.levels[c]
            keep, ok = spec["keep"], spec["train_ok"]
            seed = self.opt.seed + r
            if self.has_test:
                tr, te = keep & ok & ~self.test_s, keep & self.test_s
                if tr.sum() < 10:
                    tr = keep & ~self.test_s
                P = np.full((len(self.ys), self.K) if self.K else len(self.ys), np.nan)
                P[te] = fit_predict(X[tr], self.ys[tr], X[te], cat, lev, self.K, self.opt.model, seed)
            else:
                fold = self.folds[r]
                if ok.all():
                    P = oof(X, self.ys, cat, lev, self.K, fold, self.opt.model, seed, keep=keep)
                else:
                    P = np.full((len(self.ys), self.K) if self.K else len(self.ys), np.nan)
                    suspects = self._suspects_without(r)
                    for f in range(5):
                        te, tr = keep & (fold == f), keep & (fold != f)
                        for i in np.flatnonzero(~ok & tr):
                            now = suspects[f].get(i)
                            tr[i] = not (now == "likely" or now == self.label_level[i])
                        P[te] = fit_predict(X[tr], self.ys[tr], X[te], cat, lev, self.K, self.opt.model, seed)
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache[key] = P
        return self._cache[key]

    def _baseline(self, keep):
        """Always answering the training majority class (or mean)."""
        tr = keep & ~self.test_s
        n = len(self.ys)
        if self.K:
            P = np.tile(np.bincount(self.ys[tr], weights=self.weight[tr], minlength=self.K) / self.weight[tr].sum(), (n, 1))
        else:
            P = np.full(n, self.ys[tr].mean() if self.metric != "mae" else np.median(self.ys[tr]))
        return P

    def score(self, accepted=None, metric: str | None = None, headline=None) -> dict:
        """Score as given and after the accepted fixes, with intervals and each kind's contribution."""
        accepted = self.defaults() if accepted is None else set(accepted)
        accepted = {i for i in accepted if i in self.by_id and self.by_id[i].actionable}
        name = metric or self.metric
        kinds = [k for k in KINDS if any(self.by_id[i].kind == k for i in accepted)]
        scored = self.test_s if self.has_test else np.ones(len(self.ys), bool)
        n, B = len(self.ys), self.opt.boot
        rng = np.random.default_rng(self.opt.seed + 1)
        # Resample whole duplicate groups, so copies do not count as independent evidence.
        dups = [f for f in self.findings if f.kind == "duplicate" and f.id in accepted]
        group = pd.factorize(self._groups(dups, len(self.data))[self.sample])[0]
        idx = pd.factorize(group[scored])[0]
        G = idx.max() + 1
        W = np.zeros((B + 1, n), dtype=np.float32)
        W[0, scored] = 1
        draws = rng.multinomial(G, np.full(G, 1 / G), size=B)
        W[1:, scored] = draws[:, idx]
        W *= self.weight.astype(np.float32)
        pick = rng.integers(self.repeats, size=B)
        runs, done, total = {}, 0, 2 ** len(kinds)
        combos = [c for size in range(len(kinds) + 1) for c in combinations(kinds, size)]
        if len(combos) > 2:  # everything fixed comes second, so the headline is ready early
            combos.insert(1, combos.pop())
        for combo in combos:
            self.say("Scoring " + (" + ".join(KINDS[k].lower() for k in combo) or "as given"), 0.5 + 0.5 * done / total)
            spec = self._spec({i for i in accepted if self.by_id[i].kind in combo})
            w = W * spec["w"].astype(np.float32)
            vals = np.empty(B + 1)
            points = []
            for r in range(self.repeats):
                P = self._predict(spec, r)
                points.append(metric_batch(name, self.ys, P, w[:1])[0])
                m = np.flatnonzero(pick == r)
                if len(m):
                    vals[m + 1] = metric_batch(name, self.ys, P, w[m + 1])
            vals[0] = np.mean(points)
            runs[combo] = vals
            done += 1
            if headline and combo == tuple(kinds):
                headline(name, _ci(runs[()]), _ci(vals), _ci(vals - runs[()]))
        given, fixed = runs[()], runs[tuple(kinds)]
        contrib = {}
        K = len(kinds)
        for k in kinds:
            others = [o for o in kinds if o != k]
            v = np.zeros(B + 1)
            for size in range(K):
                for combo in combinations(others, size):
                    withk = tuple(o for o in kinds if o in combo or o == k)
                    v += factorial(size) * factorial(K - size - 1) / factorial(K) * (runs[withk] - runs[combo])
            contrib[k] = v
        all_ = np.ones(n, bool)
        spec = self._spec(accepted)
        base = metric_batch(name, self.ys, self._baseline(all_), W[:1])[0]
        base_fixed = metric_batch(name, self.ys, self._baseline(spec["keep"]), W[:1] * spec["w"])[0]
        out = dict(metric=name, metric_name=METRICS[self.task][name], lower_is_better=name in LOWER_IS_BETTER,
                   given=_ci(given), fixed=_ci(fixed), change=_ci(fixed - given),
                   contributions={k: _ci(v) for k, v in contrib.items()},
                   baseline=float(base), baseline_fixed=float(base_fixed), accepted=len(accepted),
                   n_scored=int(scored.sum()), n_scored_fixed=int((scored & spec["keep"]).sum()),
                   n_features=len(self.features), n_features_fixed=len(spec["cols"]))
        out["share_real"] = _share(out)
        out["cv_on_train"] = self._cv_on_train(name) if self.has_test else None
        out["label_ceiling"] = self._if_labels_wrong(accepted, spec, name)
        self.say("Done", 1.0)
        return out

    def _cv_on_train(self, name):
        if "cv" not in self._cache:
            E = self.enc
            fold = make_folds(strata_of(self.ys, self.K), 5, self.opt.seed)
            self._cache["cv"] = oof(E.X, self.ys, E.categorical, E.levels, self.K, fold, self.opt.model, self.opt.seed,
                                    keep=~self.test_s)
        return float(metric_batch(name, self.ys, self._cache["cv"], ((~self.test_s) * self.weight)[None])[0])

    def _if_labels_wrong(self, accepted, spec, name):
        """What the score would read if every ticked label were replaced by the suggestion. Biased upwards."""
        rows = {self.by_id[i].rows[0]: self.by_id[i] for i in accepted if self.by_id[i].kind == "label"}
        if not rows or self.has_test:
            return None
        y = self.ys.copy()
        for i, r in enumerate(self.sample):
            if r in rows:
                s = rows[r].extra["suggested"]
                y[i] = self.classes.index(s) if self.K else s
        w = (spec["w"] * self.weight)[None]
        return float(np.mean([metric_batch(name, y, self._predict(spec, r), w)[0] for r in range(self.repeats)]))

    # ------------------------------------------------------------ output

    def cleaned(self, accepted=None, drop_labels=False) -> dict[str, pd.DataFrame]:
        """Original cell text with the accepted fixes applied. Suspect labels are only removed on request, from training."""
        accepted = self.defaults() if accepted is None else set(accepted)
        fs = [f for f in self.findings if f.id in accepted and f.actionable]
        drop_cols = {c for f in fs if f.kind in ("leakage", "drift") for c in f.columns}
        keep = self._keep(accepted, np.arange(len(self.data)))
        if drop_labels:
            for f in fs:
                if f.kind == "label":
                    keep[f.rows[0]] = False
        out = {}
        for key, table, part in (("train", self.train_table, ~self.is_test), ("test", self.test_table, self.is_test)):
            if table is not None:
                t = table.text.iloc[self.pos[part & keep]]
                out[key] = t[[c for c in t.columns if c not in drop_cols]].reset_index(drop=True)
        return out

    def summary(self) -> dict:
        n = {k: sum(f.kind == k and f.level != "info" for f in self.findings) for k in KINDS}
        ex = [f for f in self.findings if f.kind == "duplicate" and f.sub == "exact"]
        return dict(rows=len(self.data), train_rows=int((~self.is_test).sum()), test_rows=int(self.is_test.sum()),
                    features=len(self.features), task=self.task, classes=self.classes, model=MODELS[self.opt.model],
                    metric=self.metric, repeats=self.repeats, modelled_rows=len(self.sample), counts=n,
                    extra_copies=sum(len(f.rows) - 1 for f in ex), expected_copies=round(self.dup["expected"], 1),
                    likely_label=sum(f.kind == "label" and f.level == "likely" for f in self.findings),
                    drift_auc=self.drift["auc"] if self.drift else None, notes=self.notes)


def _num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _ci(v):
    b = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
    return dict(value=float(v[0]), low=float(lo), high=float(hi))


def _share(o):
    """Share of the improvement over the trivial baseline that survives the fixes."""
    a, b = o["given"]["value"] - o["baseline"], o["fixed"]["value"] - o["baseline_fixed"]
    if o["lower_is_better"]:
        a, b = -a, -b
    return float(b / a) if a > 1e-9 else None


def examine(train, target, test=None, progress=None, **options) -> Examination:
    th = options.pop("thresholds", None)
    opt = Options(**options)
    return Examination(train, target, test, replace(opt, thresholds=th) if th else opt, progress)
