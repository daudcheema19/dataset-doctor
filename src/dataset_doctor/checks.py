"""The four checks. Each returns evidence; nothing here decides that a finding is true."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .modeling import explained, make_folds, metric, oof, strata_of


@dataclass(frozen=True)
class Thresholds:
    """Tuned on the TUNE datasets only (experiments/tune.py), then frozen."""

    leak_copy: float = 0.97  # one column explains this share of the target: strong, whatever the others do
    leak_high: float = 0.90  # strong if it also beats the others
    leak_min: float = 0.30  # below this a column is never flagged for beating the rest
    leak_margin: float = 0.05  # how much better than all other columns together
    dup_q: float = 0.01  # false discovery rate against coincidence, exact and near
    dup_safety: float = 3.0  # multiply expected coincidences by this
    label_margin: float = 0.70  # predicted probability gap: likely
    label_margin_low: float = 0.40  # possible
    label_z: float = 6.0  # regression residual in robust spreads: likely
    label_z_low: float = 4.5
    drift_auc: float = 0.60  # one column separates train from test this well


ID_NAME = re.compile(r"(^|[_\s-])(id|idx|index|uuid|guid|key|row|rownum|instant|record|serial|unnamed.*|number|no)($|[_\s-])|"
                     r"^id|[a-z]I[dD]$|_id$|^unnamed", re.I)


def bh(p, q, m=None):
    """Benjamini-Hochberg: mask of discoveries among p, given m tests in total."""
    p = np.asarray(p, float)
    if not len(p):
        return np.zeros(0, bool)
    m = m or len(p)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / m
    out = np.zeros(len(p), bool)
    if ok.any():
        out[order[: np.flatnonzero(ok).max() + 1]] = True
    return out


# ------------------------------------------------------------ identifiers

def identifiers(data: pd.DataFrame, target: str, n_file: int):
    """Integer columns that number the rows. Returns {column: (level, reason)}."""
    found = {}
    for c in data.columns:
        if c == target or data[c].dtype == object:
            continue
        v = data[c].dropna().to_numpy()
        if len(v) < 20 or not np.all(v == np.round(v)):
            continue
        uniq = len(np.unique(v)) / len(v)
        named = bool(ID_NAME.search(c))
        if uniq == 1:
            steps = np.diff(v)
            if np.all(steps == 1):
                found[c] = ("strong", "it counts the rows one by one")
                continue
            if named:
                found[c] = ("strong", "every value is a different whole number and the name looks like an identifier")
                continue
            if np.all(steps > 0) or np.all(steps < 0):
                found[c] = ("possible", "every value is different and the file is sorted by it")
        elif uniq > 0.9 and named:
            found[c] = ("strong", f"{uniq:.0%} of its whole-number values are different and the name looks like an identifier")
    return found


# ---------------------------------------------------------------- leakage

def _table_oof(v, y, n_classes, fold):
    """Out-of-fold predictions from the target rate (or mean) of each category."""
    codes = np.where(np.isnan(v), np.nanmax(np.r_[v, 0]) + 1, v).astype(int)
    m = codes.max() + 1
    P = np.zeros((len(y), n_classes)) if n_classes else np.zeros(len(y))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        cnt = np.bincount(codes[tr], minlength=m).astype(float)
        if n_classes:
            prior = np.bincount(y[tr], minlength=n_classes) / tr.sum()
            tab = np.zeros((m, n_classes))
            np.add.at(tab, (codes[tr], y[tr]), 1)
            P[te] = ((tab + 2 * prior) / (cnt + 2)[:, None])[codes[te]]
        else:
            s = np.bincount(codes[tr], weights=y[tr], minlength=m)
            P[te] = ((s + 2 * y[tr].mean()) / (cnt + 2))[codes[te]]
    return P


def _tree_oof(v, y, n_classes, fold):
    n = len(y)
    kw = dict(max_leaf_nodes=32, min_samples_leaf=max(3, n // 200), random_state=0)
    P = np.zeros((n, n_classes)) if n_classes else np.zeros(n)
    X = v[:, None]
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        est = (DecisionTreeClassifier if n_classes else DecisionTreeRegressor)(**kw).fit(X[tr], y[tr])
        if n_classes:
            P[np.ix_(te, est.classes_.astype(int))] = est.predict_proba(X[te])
        else:
            P[te] = est.predict(X[te])
    return P


def column_strength(v, y, categorical, n_classes, fold):
    P = (_table_oof if categorical else _tree_oof)(v, y, n_classes, fold)
    return explained(y, P, n_classes), P


def leakage(X, y, names, categorical, levels, n_classes, th: Thresholds, seed=0):
    """Rank columns by how well each predicts the target alone; compare the top ones with all the rest together."""
    fold = make_folds(strata_of(y, n_classes), 5, seed)
    alone, preds = np.zeros(len(names)), {}
    for j in range(len(names)):
        alone[j], preds[j] = column_strength(X[:, j], y, categorical[j], n_classes, fold)
    order = np.argsort(-alone)
    main = "r2" if not n_classes else "auc"
    solo = {j: metric(main, y, preds[j]) for j in order[:5]}
    flagged, rest_seen = {}, {}
    top = [j for j in order[:4] if alone[j] >= th.leak_min]
    for k in range(1, len(top) + 1):
        rest = np.setdiff1d(np.arange(len(names)), top[:k])
        P = oof(X[:, rest], y, categorical[rest], levels[rest], n_classes, fold, light=True, seed=seed)
        r_exp, r_met = explained(y, P, n_classes), metric(main, y, P)
        rest_seen[k] = (r_exp, r_met)
        weakest = top[k - 1]
        beats = alone[weakest] > max(r_exp, 0) + th.leak_margin and solo[weakest] > r_met + 0.2 * th.leak_margin
        if beats:
            for j in top[:k]:
                flagged.setdefault(j, (r_exp, r_met, k))
    out = []
    for j in top:
        if alone[j] < th.leak_high and j not in flagged:
            continue
        r_exp, r_met, size = flagged.get(j) or (*rest_seen[top.index(j) + 1], 0)
        gap = alone[j] - max(r_exp, 0)
        # Three or more columns that each beat the rest are more likely one legitimate strong signal than several leaks.
        few = size in (1, 2)
        level = ("strong" if alone[j] >= th.leak_copy or (few and alone[j] >= th.leak_high) else
                 "likely" if few and gap >= 3 * th.leak_margin else "possible")
        blank = np.isnan(X[:, j]).astype(float)
        blank_share = 0.0
        if 0 < blank.mean() < 1:
            blank_share = column_strength(blank, y, True, n_classes, fold)[0]
        out.append(dict(column=names[j], alone=float(alone[j]), rest=float(max(r_exp, 0)), alone_score=float(solo[j]),
                        rest_score=float(r_met), blank=float(max(blank_share, 0)), level=level, metric=main))
    parts = _sum_of_columns(X, y, names, categorical) if not n_classes else None
    return out, dict(zip(names, alone.tolist())), parts


def _sum_of_columns(X, y, names, categorical):
    """Is the target an exact linear combination of a few columns (a total and its parts)?"""
    num = [j for j in np.flatnonzero(~categorical) if not np.isnan(X[:, j]).any() and np.ptp(X[:, j]) > 0]
    if not num or np.ptp(y) == 0:
        return None

    def resid(cols):
        A = np.c_[np.ones(len(y)), X[:, cols]]
        A = A / np.maximum(np.abs(A).max(0), 1e-300)
        r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        return 1 - r.var() / y.var()

    if len(num) >= len(y) // 4 or resid(num) < 1 - 1e-6:
        return None
    # Backward elimination to the columns that are needed.
    for j in list(num):
        if len(num) > 1:
            fewer = [i for i in num if i != j]
            if resid(fewer) >= 1 - 1e-6:
                num = fewer
    return [names[j] for j in num] if len(num) <= 6 else None


# ------------------------------------------------------------- duplicates

def _codes(data: pd.DataFrame) -> np.ndarray:
    return np.column_stack([pd.factorize(data[c], use_na_sentinel=False)[0] for c in data.columns])


def _coarse(code, value, numeric):
    """At most 16 levels, for the dependence tree."""
    if numeric and len(np.unique(code)) > 16:
        r = pd.Series(value).rank(method="average", pct=True, na_option="top").to_numpy()
        return pd.factorize(np.floor(r * 15.999))[0]
    cnt = np.bincount(code)
    keep = np.argsort(-cnt)[:15]
    m = np.full(len(cnt), 15)
    m[keep] = np.arange(len(keep))
    return m[code]


def _log_chance(C, data, rng):
    """log p(value | coarse parent) for each cell under a dependence tree, leaving the row itself out."""
    n, d = C.shape
    B = np.column_stack([_coarse(C[:, j], data.iloc[:, j].to_numpy() if data.dtypes.iloc[j] != object else None,
                                 data.dtypes.iloc[j] != object) for j in range(d)])
    parent = np.full(d, -1)
    if d > 1:
        s = rng.choice(n, min(n, 3000), replace=False)
        use = np.arange(d) if d <= 60 else np.sort(rng.choice(d, 60, replace=False))
        k = len(use)
        MI = np.zeros((k, k))
        H = [np.eye(16)[B[s, j]] for j in use]
        for a in range(k):
            pa = H[a].mean(0)
            for b in range(a + 1, k):
                J = H[a].T @ H[b] / len(s)
                E = np.outer(pa, H[b].mean(0))
                nz = J > 0
                MI[a, b] = np.sum(J[nz] * np.log(J[nz] / E[nz])) + 1e-9
        T = minimum_spanning_tree(-MI).toarray()
        T = (T != 0) | (T != 0).T
        seen, stack = {0}, [0]
        while stack:
            a = stack.pop()
            for b in np.flatnonzero(T[a]):
                if b not in seen:
                    seen.add(b)
                    parent[use[b]] = use[a]
                    stack.append(b)
    L = np.zeros((n, d))
    for j in range(d):
        c = np.bincount(C[:, j])
        pj = (c[C[:, j]] - 1 + 0.5) / (n - 1 + 0.5 * len(c))
        if parent[j] >= 0:
            b = B[:, parent[j]]
            pair = pd.factorize(C[:, j].astype(np.int64) * 16 + b)[0]
            cp, cb = np.bincount(pair)[pair] - 1, np.bincount(b)[b] - 1
            pj = np.maximum((cp + 2 * pj) / (cb + 2), 1e-12)
            # Then the parent's exact value, which matters when one column is computed from another.
            v = C[:, parent[j]]
            pair = pd.factorize(C[:, j].astype(np.int64) * (v.max() + 1) + v)[0]
            # One more row is left out: a near copy must not vouch for its twin.
            cp, cv = np.maximum(np.bincount(pair)[pair] - 2, 0), np.maximum(np.bincount(v)[v] - 2, 0)
            pj = np.maximum((cp + 2 * pj) / (cv + 2), 1e-12)
        L[:, j] = np.log(pj)
    return L


def _components(n, a, b):
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def duplicates(data: pd.DataFrame, th: Thresholds, seed=0, near=True, max_near=20_000):
    """Exact groups and near-duplicate groups, each with the number of copies that coincidence would give."""
    rng = np.random.default_rng(seed)
    data = data.loc[:, [c for c in data.columns if data[c].nunique(dropna=False) > 1]]
    n = len(data)
    out = dict(exact=[], near=[], expected=0.0, near_checked=0, n_unique=n)
    if data.shape[1] == 0 or n < 2:
        return out
    C = _codes(data)
    H = np.empty(C.shape, dtype=np.uint64)
    for j in range(C.shape[1]):
        H[:, j] = rng.integers(0, 2**63, C[:, j].max() + 1, dtype=np.uint64)[C[:, j]]
    full = H.sum(axis=1, dtype=np.uint64)
    gid, _ = pd.factorize(full)
    first = np.unique(gid, return_index=True)[1]
    size = np.bincount(gid)
    U, Cu = data.iloc[first].reset_index(drop=True), C[first]
    nu = len(first)
    out["n_unique"] = nu
    if nu < 3:
        return out
    L = _log_chance(Cu, U, rng)
    logp = L.sum(1)
    expect = np.minimum(th.dup_safety * (n - 1) * np.exp(logp), 1e6)
    out["expected"] = float(np.minimum(expect / th.dup_safety, size - 1 + 1.0)[size > 1].sum())
    multi = np.flatnonzero(size > 1)
    p = stats.poisson.sf(size[multi] - 2, expect[multi])
    sure = bh(p, th.dup_q, nu)
    members = {g: r for g, r in pd.Series(np.arange(n)).groupby(gid).indices.items() if size[g] > 1}
    for g, pv, s in zip(multi, p, sure):
        out["exact"].append(dict(rows=members[g].tolist(), chance=float(min(1, pv)),
                                 level="strong" if s else "possible"))
    if not near:
        return out

    # Near duplicates among distinct rows.
    pick = np.arange(nu) if nu <= max_near else np.sort(rng.choice(nu, max_near, replace=False))
    out["near_checked"] = len(pick)
    ea, eb, ep, why = [], [], [], []
    d = Cu.shape[1]
    # (1) identical except for one column
    if d >= 3:
        Hu, fu = H[first], full[first]
        best = {}
        for j in range(d):
            h = fu - Hu[:, j]
            o = np.argsort(h, kind="stable")
            same = np.flatnonzero(h[o][1:] == h[o][:-1])
            if len(same) > 5 * nu:
                continue
            for a, b in zip(o[same], o[same + 1]):
                e = th.dup_safety * d * (n - 1) * np.exp(min(logp[a] - L[a, j], logp[b] - L[b, j]))
                pv = -np.expm1(-e)
                key = (min(a, b), max(a, b))
                if key not in best or pv < best[key][0]:
                    best[key] = (pv, j)
        for (a, b), (pv, j) in best.items():
            ea.append(a), eb.append(b), ep.append(pv), why.append(("one", data.columns[j]))
    # (2) every number shifted slightly
    num = [c for c in U.columns if U[c].dtype != object and U[c].nunique() > 10]
    if len(num) >= 2 and len(pick) >= 50:
        Z = U[num].iloc[pick]
        sd = Z.std().replace(0, 1).fillna(1)
        Z = ((Z - Z.median()) / sd).clip(-8, 8).fillna(0).to_numpy()
        cats = [U.columns.get_loc(c) for c in U.columns if c not in num]
        K = Cu[pick][:, cats]
        cat_chance = np.exp(L[pick][:, cats].sum(1)) if cats else np.ones(len(pick))
        k = 6
        D, I = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
        rows = np.arange(len(Z))
        self_col = (I == rows[:, None]).argmax(1)
        self_col[~(I == rows[:, None]).any(1)] = k
        mask = np.ones_like(D, bool)
        mask[rows, self_col] = False
        D, I = D[mask].reshape(len(Z), k), I[mask].reshape(len(Z), k)
        good = D[:, 1] > 0
        if good.sum() >= 50:
            lr = np.log(D[good][:, -1:] / np.maximum(D[good][:, 1:-1], 1e-300)).mean(1)
            # E[log(d_k / d_j)] = (1/dim) * sum_{i=j}^{k-1} 1/i, averaged over j = 2..k-1
            c = np.mean([sum(1 / i for i in range(j, k)) for j in range(2, k)])
            dim = float(np.clip(c / max(lr.mean(), 1e-9), 1, 100))
            ratio = np.where(good, D[:, 0] / np.maximum(D[:, -1], 1e-300), 1.0)
            pv = -np.expm1((k - 1) * np.log1p(-np.minimum(ratio**dim, 1 - 1e-16)))
            pv = pv * cat_chance  # the other columns have to match exactly as well
            close = (np.abs(Z - Z[I[:, 0]]).max(1) < 0.25) & (K == K[I[:, 0]]).all(1)
            for i in np.flatnonzero(good & close & (pv < th.dup_q)):
                ea.append(pick[i]), eb.append(pick[I[i, 0]]), ep.append(pv[i]), why.append(("shift", None))
    if ea:
        ea, eb, ep = np.array(ea), np.array(eb), np.array(ep)
        keep = np.flatnonzero(bh(ep, th.dup_q, nu))
        if len(keep):
            comp = _components(nu, ea[keep], eb[keep])
            cs = np.bincount(comp)
            info = {}
            for e in keep:
                c = comp[ea[e]]
                if c not in info or ep[e] > info[c][0]:
                    info[c] = (float(ep[e]), why[e])
            for c, idx in pd.Series(np.arange(nu)).groupby(comp).indices.items():
                if cs[c] > 1:
                    pv, (kind, col) = info[c]
                    out["near"].append(dict(rows=first[idx].tolist(), chance=pv, how=kind, column=col, level="likely"))
    return out


# ----------------------------------------------------------------- labels

def label_errors(y, P, n_classes, th: Thresholds):
    """Rows whose given target disagrees with out-of-fold predictions. Returns (row, level, strength, suggestion)."""
    ok = np.flatnonzero(~np.isnan(P if P.ndim == 1 else P[:, 0]))
    y, P = y[ok], P[ok]
    out = []
    if n_classes:
        n = len(y)
        own = P[np.arange(n), y]
        # Confident learning: a class is "confident" for a row when its probability reaches the average
        # probability that class gets on rows that carry it.
        t = np.array([own[y == c].mean() if (y == c).any() else np.inf for c in range(n_classes)])
        Q = np.where(P >= t, P, -1.0)
        Q[np.arange(n), y] = -1.0
        j = Q.argmax(1)
        margin = P[np.arange(n), j] - own
        for i in np.flatnonzero((Q.max(1) >= 0) & (margin >= th.label_margin_low)):
            out.append((int(ok[i]), "likely" if margin[i] >= th.label_margin else "possible", float(margin[i]), int(j[i])))
    else:
        r = y - P
        order = np.argsort(P)
        # Local spread: errors are usually larger where predictions are larger.
        w = max(25, len(y) // 20)
        a = pd.Series(np.abs(r[order]))
        spread = np.empty(len(y))
        spread[order] = 1.4826 * a.rolling(w, center=True, min_periods=10).median().bfill().ffill().to_numpy()
        spread = np.maximum(spread, 0.5 * 1.4826 * np.median(np.abs(r)))
        z = np.abs(r) / np.maximum(spread, 1e-300)
        for i in np.flatnonzero(z >= th.label_z_low):
            out.append((int(ok[i]), "likely" if z[i] >= th.label_z else "possible", float(z[i]), float(P[i])))
    return sorted(out, key=lambda t: -t[2])


# ------------------------------------------------------------------ drift

def drift(X, is_test, names, categorical, levels, th: Thresholds, seed=0, cap=3000):
    """Can a classifier tell train rows from test rows, and which columns let it?"""
    rng = np.random.default_rng(seed)
    a, b = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    a = rng.choice(a, min(len(a), cap), replace=False)
    b = rng.choice(b, min(len(b), cap), replace=False)
    s = np.r_[a, b]
    z = is_test[s].astype(int)
    fold = make_folds(z, 5, seed)
    P = oof(X[s], z, categorical, levels, 2, fold, light=True, seed=seed)
    n1, n0 = z.sum(), (1 - z).sum()
    auc = metric("auc", z, P)
    se = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    cols, ps = [], []
    for j, c in enumerate(names):
        va, vb = X[a, j], X[b, j]
        _, Pj = column_strength(X[s, j], z, categorical[j], 2, fold)
        if categorical[j]:
            m = int(levels[j]) + 1
            tab = np.array([np.bincount(np.where(np.isnan(v), m - 1, v).astype(int), minlength=m) for v in (va, vb)])
            tab = tab[:, tab.sum(0) > 0]
            p = stats.chi2_contingency(tab)[1] if tab.shape[1] > 1 else 1.0
        else:
            fa, fb = va[~np.isnan(va)], vb[~np.isnan(vb)]
            p = stats.ks_2samp(fa, fb, method="asymp").pvalue if len(fa) and len(fb) else 1.0
            na, nb = len(va) - len(fa), len(vb) - len(fb)
            if na + nb and len(fa) + len(fb):
                p = min(1.0, 2 * min(p, stats.fisher_exact([[na, len(fa)], [nb, len(fb)]])[1]))
        cols.append(dict(column=c, auc=float(max(0.5, metric("auc", z, Pj))), p=float(p)))
        ps.append(p)
    hit = bh(ps, 0.01)
    flagged = [c for c, h in zip(cols, hit) if h and c["auc"] >= th.drift_auc]
    return dict(auc=float(auc), differs=bool(auc > 0.5 + 4 * se), columns=sorted(flagged, key=lambda c: -c["auc"]))
