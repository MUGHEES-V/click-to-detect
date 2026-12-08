"""The tiny classifier: ridge-penalised logistic regression, written in numpy and fitted by Newton's method.

A few hundred rows and a few hundred columns, so it fits in well under a second. The clicks give the
positive rows. The negatives are chosen by `negatives`, from the same picture, without any labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FeatureMap


def l2_rows(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


@dataclass
class Model:
    mean: np.ndarray       # per channel, from the clicked picture only
    scale: np.ndarray
    weights: np.ndarray    # channels
    bias: float
    reference: float       # median score of the clicked cells: what "like a click" means on this scale

    def scores(self, fm: FeatureMap) -> np.ndarray:
        """Logit of every cell. Cells that are mostly padding get -inf."""
        x = (l2_rows(fm.feats) - self.mean) / self.scale
        z = x @ self.weights + self.bias
        z = np.where(fm.valid, z, -np.inf)
        return z.astype(np.float32)


def standardiser(fm: FeatureMap) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of the usable cells of the clicked picture. Other pictures are scaled with these."""
    x = l2_rows(fm.feats[fm.valid])
    return x.mean(axis=0), x.std(axis=0) + 1e-3


def fit_logistic(x: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, iterations: int = 30) -> tuple[np.ndarray, float]:
    """Minimise sum(w * log(1 + exp(-s * z))) + lam / 2 * |weights|^2 with s = +1 for y = 1 and -1 otherwise.

    The weights `w` should add up to one. The bias is not penalised.
    """
    n, d = x.shape
    a = np.hstack([x, np.ones((n, 1), x.dtype)]).astype(np.float64)
    sign = np.where(y > 0, 1.0, -1.0)
    ridge = np.full(d + 1, lam)
    ridge[-1] = 0.0
    theta = np.zeros(d + 1)

    def loss(t):
        return float(np.sum(w * np.logaddexp(0.0, -sign * (a @ t))) + 0.5 * np.sum(ridge * t * t))

    current = loss(theta)
    for _ in range(iterations):
        z = a @ theta
        p = 1.0 / (1.0 + np.exp(-z))
        grad = a.T @ (w * (p - (y > 0))) + ridge * theta
        hess = (a * (w * p * (1 - p))[:, None]).T @ a + np.diag(ridge + 1e-9)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while t > 1e-4:
            candidate = theta - t * step
            value = loss(candidate)
            if value <= current:
                break
            t *= 0.5
        else:
            break
        done = current - value < 1e-10
        theta, current = candidate, value
        if done:
            break
    return theta[:-1], float(theta[-1])


def negatives(fm: FeatureMap, click_cells: list[tuple[int, int]], clicks_xy: np.ndarray, exclude_px: float, n: int,
              mode: str, rng: np.random.Generator, prototype: np.ndarray | None) -> list[tuple[int, int]]:
    """Cells to use as negatives. The user gives none, so they are guessed.

    random   usable cells drawn at random, at least `exclude_px` from every click
    far      the same, but from a pool five times as large keep the `n` cells least like the clicked ones
             (cosine to the mean of the clicked features), so that unclicked plants are less likely to be taken
    """
    rows, cols = fm.shape
    rr, cc = np.nonzero(fm.valid)
    if len(rr) == 0:
        return []
    x = (cc + 0.5) * fm.cell_w
    y = (rr + 0.5) * fm.cell_h
    if len(clicks_xy):
        dist = np.hypot(x[:, None] - clicks_xy[None, :, 0], y[:, None] - clicks_xy[None, :, 1]).min(axis=1)
        keep = dist >= exclude_px
        if keep.sum() >= 10:
            rr, cc = rr[keep], cc[keep]
    pool = n * 5 if mode == "far" else n
    pick = rng.choice(len(rr), size=min(pool, len(rr)), replace=False)
    rr, cc = rr[pick], cc[pick]
    if mode == "far" and prototype is not None and len(rr) > n:
        f = l2_rows(fm.feats[rr, cc])
        sim = f @ (prototype / (np.linalg.norm(prototype) + 1e-6))
        order = np.argsort(sim)[:n]
        rr, cc = rr[order], cc[order]
    return list(zip(rr.tolist(), cc.tolist()))


def positive_cells(fm: FeatureMap, clicks_xy: np.ndarray, spread_px: float) -> list[list[tuple[int, int]]]:
    """For each click, its cell and, when `spread_px` is above zero, the usable cells whose centres lie within that distance."""
    out = []
    for x, y in clicks_xy:
        r, c = fm.cell_of(x, y)
        cells = [(r, c)]
        if spread_px > 0:
            reach_r = int(np.ceil(spread_px / fm.cell_h))
            reach_c = int(np.ceil(spread_px / fm.cell_w))
            for rr in range(max(0, r - reach_r), min(fm.shape[0], r + reach_r + 1)):
                for cc in range(max(0, c - reach_c), min(fm.shape[1], c + reach_c + 1)):
                    cx, cy = fm.centre(rr, cc)
                    if (rr, cc) != (r, c) and fm.valid[rr, cc] and np.hypot(cx - x, cy - y) <= spread_px:
                        cells.append((rr, cc))
        out.append(cells)
    return out


def train(fm: FeatureMap, clicks_xy: np.ndarray, lam: float, mode: str, n_neg: int, exclude_px: float,
          spread_px: float, seed: int) -> Model:
    """Fit the classifier on one picture from the clicks. `seed` fixes the choice of negatives."""
    clicks_xy = np.asarray(clicks_xy, dtype=np.float64).reshape(-1, 2)
    if len(clicks_xy) == 0:
        raise ValueError("at least one click is needed")
    mean, scale = standardiser(fm)
    groups = positive_cells(fm, clicks_xy, spread_px)
    click_cells = [g[0] for g in groups]
    proto = l2_rows(np.stack([fm.feats[r, c] for r, c in click_cells])).mean(axis=0)
    rng = np.random.default_rng(seed)
    neg = negatives(fm, click_cells, clicks_xy, exclude_px, n_neg, mode, rng, proto)

    rows, weights = [], []
    for g in groups:
        for r, c in g:
            rows.append(fm.feats[r, c])
            weights.append(1.0 / len(g))
    n_pos = len(rows)
    for r, c in neg:
        rows.append(fm.feats[r, c])
    # Half of the total weight goes to the positives and half to the negatives, however many of each there are.
    wpos = np.asarray(weights) / (2.0 * np.sum(weights))
    wneg = np.full(len(neg), 0.5 / max(len(neg), 1))
    x = (l2_rows(np.stack(rows)) - mean) / scale
    y = np.concatenate([np.ones(n_pos), np.zeros(len(neg))])
    w = np.concatenate([wpos, wneg])
    theta, bias = fit_logistic(x, y, w, lam)
    firsts, i = [], 0               # the first row of every click's group is the clicked cell itself
    for g in groups:
        firsts.append(i)
        i += len(g)
    reference = float(np.median([x[j] @ theta + bias for j in firsts]))
    return Model(mean, scale, theta, bias, reference)
