"""From clicks to detections.

1. Size. A first pass with the small fast network at its finest grid gives a score map for the clicked
   picture; how far each click's score stays above the half way point between its peak and the background gives the plant size in pixels. Nothing
   but the click positions and the picture goes in: no box sizes, and it works from a single click.
2. Scale. The cell step is `step` times that size, rounded to a rung of the scale ladder.
3. Fit. Features of the clicked picture at that scale; the clicked cells are positives, the negatives are
   guessed (see classify.negatives); the classifier is fitted in well under a second.
4. Score and peaks. Every picture is scored cell by cell; peaks above a threshold relative to the click
   scores, at least `nms` times the plant size apart, are the detections.

Features come from a `provider`, a function (picture id, engine key, rung) -> FeatureMap, so the same code
runs on a cache of the dataset, on a live backbone, or on a fake feature function in the tests.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .classify import Model, train
from .features import FeatureMap, rung_for_step

STRIDES = {"dino": 14, "shuffle-s2": 8, "shuffle-s3": 16}
# The finest rung each engine may use. DINO costs about four times as much for every doubling of the scale,
# so it is not asked for cells much finer than its own patch.
MAX_RUNG = {"dino": 2, "shuffle-s2": 4, "shuffle-s3": 4}


def rung_of(engine: str, step_px: float) -> int:
    """The rung of the scale ladder that gives cells closest to `step_px` pixels, within the engine's limit."""
    return min(rung_for_step(step_px, STRIDES[engine]), MAX_RUNG[engine])

# The size pass. Fixed, not tuned: see PROTOCOL.md.
SIZE_ENGINE = "shuffle-s2"
SIZE_RUNG = 0
SIZE_LAMBDA = 0.01
SIZE_NEGATIVES = 400
SIZE_EXCLUDE_CELLS = 3.0
SIZE_SMOOTH = 0.7
SIZE_LEVEL = 0.5          # the size is where the score falls halfway from its peak to the background level
SIZE_DIRECTIONS = 16
SIZE_REACH_CELLS = 40
SIZE_FALLBACK_CELLS = 6.0

Provider = Callable[[str, str, int], FeatureMap]


@dataclass(frozen=True)
class Params:
    engine: str = "dino"
    step: float = 0.45        # cell side divided by the plant size
    lam: float = 0.01         # ridge penalty
    neg: str = "random"       # "random" or "far", see classify.negatives
    n_neg: int = 400
    exclude: float = 1.5      # negatives lie at least this many plant sizes from every click
    spread: float = 0.0       # cells within this many plant sizes of a click are positives too
    thr: float = 0.5          # threshold: this share of the median click score (logit)
    nms: float = 0.7          # minimum distance between detections, in plant sizes
    smooth: float = 0.0       # Gaussian smoothing of the score map, in cells

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def load(path: str | Path, engine: str) -> "Params":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return Params(**data["engines"][engine])

    def with_(self, **changes) -> "Params":
        return replace(self, **changes)


@dataclass
class Plan:
    size_px: float            # estimated plant size
    step_px: float            # the cell side asked for
    rung: int                 # the rung that gets closest to it


def _smooth(z: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    floor = float(z[valid].min()) if valid.any() else 0.0
    out = np.where(valid, z, floor).astype(np.float32)
    if sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    return out


def estimate_size(fm: FeatureMap, clicks_xy: np.ndarray, seed: int) -> float:
    """Plant size in pixels from the clicks and the picture alone."""
    model = train(fm, clicks_xy, SIZE_LAMBDA, "random", SIZE_NEGATIVES, SIZE_EXCLUDE_CELLS * fm.cell, 0.0, seed)
    z = _smooth(model.scores(fm), fm.valid, SIZE_SMOOTH)
    background = float(np.median(z[fm.valid])) if fm.valid.any() else 0.0
    radii = []
    for x, y in np.asarray(clicks_xy, dtype=np.float64).reshape(-1, 2):
        r, c = fm.cell_of(x, y)
        peak = float(z[max(0, r - 1):r + 2, max(0, c - 1):c + 2].max())
        if peak <= background:
            continue
        level = background + SIZE_LEVEL * (peak - background)
        reach = []
        for a in np.linspace(0, 2 * np.pi, SIZE_DIRECTIONS, endpoint=False):
            t, found = 0.5, float(SIZE_REACH_CELLS)
            while t <= SIZE_REACH_CELLS:
                px, py = x + t * fm.cell * np.cos(a), y + t * fm.cell * np.sin(a)
                if not (0 <= px < fm.width and 0 <= py < fm.height):
                    found = t
                    break
                rr, cc = fm.cell_of(px, py)
                if (not fm.valid[rr, cc]) or z[rr, cc] < level:
                    found = t
                    break
                t += 0.5
            reach.append(found)
        radii.append(float(np.median(reach)))
    if not radii:
        return SIZE_FALLBACK_CELLS * fm.cell
    return float(2.0 * np.median(radii) * fm.cell)


def plan(provider: Provider, clicked: str, clicks_xy: np.ndarray, params: Params, seed: int, size_px: float | None = None,
         step_px: float | None = None) -> Plan:
    """Size, step and rung. `size_px` may be passed in when it has been worked out before (it does not depend on the settings).
    `step_px` fixes the cell side directly; only the stride analysis uses it."""
    if size_px is None:
        size_px = estimate_size(provider(clicked, SIZE_ENGINE, SIZE_RUNG), clicks_xy, seed)
    size = size_px
    step = step_px if step_px is not None else params.step * size
    return Plan(size, step, rung_of(params.engine, step))


def fit(provider: Provider, clicked: str, clicks_xy: np.ndarray, params: Params, p: Plan, seed: int) -> Model:
    fm = provider(clicked, params.engine, p.rung)
    return train(fm, clicks_xy, params.lam, params.neg, params.n_neg, params.exclude * p.size_px,
                 params.spread * p.size_px, seed)


def find_peaks(z: np.ndarray, valid: np.ndarray, cell_w: float, cell_h: float, threshold: float,
               nms_px: float, smooth: float = 0.0, refine: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Peaks of a score map. Returns pixel positions (n, 2) as x, y and their scores, best first.

    A peak is a cell that is the highest within a window of about `nms_px` and at least `threshold`.
    Candidates are then thinned greedily, best first, so that no two kept peaks are closer than `nms_px`.
    """
    zs = _smooth(z, valid, smooth)
    zs = np.where(valid, zs, -1e9).astype(np.float32)
    reach = max(1, int(round(0.5 * nms_px / min(cell_w, cell_h))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    top = cv2.dilate(zs, kernel)
    rr, cc = np.nonzero((zs >= top) & (zs >= threshold) & valid)
    if len(rr) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    score = zs[rr, cc]
    order = np.argsort(-score, kind="stable")
    rr, cc, score = rr[order], cc[order], score[order]
    x = (cc + 0.5) * cell_w
    y = (rr + 0.5) * cell_h
    kept: list[int] = []
    kx = np.empty(len(rr))
    ky = np.empty(len(rr))
    for i in range(len(rr)):
        if kept and np.any(np.hypot(kx[:len(kept)] - x[i], ky[:len(kept)] - y[i]) < nms_px):
            continue
        kx[len(kept)], ky[len(kept)] = x[i], y[i]
        kept.append(i)
    idx = np.asarray(kept)
    rows, cols = zs.shape
    px = x[idx].copy()
    py = y[idx].copy()
    if refine:
        for n, i in enumerate(idx):
            r, c = rr[i], cc[i]
            if 0 < c < cols - 1 and 0 < r < rows - 1:
                left, mid, right = zs[r, c - 1], zs[r, c], zs[r, c + 1]
                up, down = zs[r - 1, c], zs[r + 1, c]
                if min(left, right, up, down) > -1e8:
                    dx = left - 2 * mid + right
                    dy = up - 2 * mid + down
                    if dx < 0:
                        px[n] += np.clip(0.5 * (left - right) / dx, -0.5, 0.5) * cell_w
                    if dy < 0:
                        py[n] += np.clip(0.5 * (up - down) / dy, -0.5, 0.5) * cell_h
    return np.column_stack([px, py]), score[idx]


def detect(fm: FeatureMap, model: Model, params: Params, p: Plan) -> tuple[np.ndarray, np.ndarray]:
    """Points (x, y in pixels of the original picture) and their scores for one picture."""
    z = model.scores(fm)
    threshold = params.thr * model.reference if model.reference > 0 else 0.0
    return find_peaks(z, fm.valid, fm.cell_w, fm.cell_h, threshold, params.nms * p.size_px, params.smooth)
