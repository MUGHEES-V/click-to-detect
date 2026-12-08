"""Simulated clicks, running a session, and scoring it. No torch in here."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .dataset import Session, images
from .detect import Params, Provider, detect, fit, plan
from .match import Score, score

# The pass marks of exg-plant-counter, unchanged. Written down before the first run: see PROTOCOL.md.
PASS_F1 = 0.90
PASS_COUNT_ERROR = 0.10
# The picture the clicks are taken from is the first one, in file-name order, with at least this many boxes.
CLICK_PICTURE_MIN_BOXES = 20


def passes(s: Score) -> bool:
    return s.f1 >= PASS_F1 and abs(s.count_error) <= PASS_COUNT_ERROR


def clicks_for(pics: list["Picture"], k: int, seed: int) -> tuple["Picture", np.ndarray]:
    clicked = pics[click_picture([len(p.boxes) for p in pics])]
    return clicked, draw_clicks(clicked.boxes, k, seed)


def click_picture(box_counts: list[int]) -> int:
    """Index of the picture to click on. The first with enough boxes; if none has, the one with the most."""
    for i, n in enumerate(box_counts):
        if n >= CLICK_PICTURE_MIN_BOXES:
            return i
    return int(np.argmax(box_counts))


def centres(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([boxes[:, 0] + boxes[:, 2] / 2.0, boxes[:, 1] + boxes[:, 3] / 2.0])


def draw_clicks(boxes: np.ndarray, k: int, seed: int) -> np.ndarray:
    """K box centres. One permutation per seed, so the clicks for K = 3 are the first three of those for K = 5."""
    order = np.random.default_rng(seed).permutation(len(boxes))
    return centres(boxes)[order[:k]]


def label_spacing(boxes: np.ndarray) -> float:
    """Median distance from a labelled plant to its nearest labelled neighbour. For analysis only, never given to the tool."""
    c = centres(boxes)
    if len(c) < 2:
        return float("nan")
    d = np.hypot(c[:, None, 0] - c[None, :, 0], c[:, None, 1] - c[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


@dataclass
class Picture:
    name: str
    id: str
    boxes: np.ndarray
    megapixels: float


def pictures_of(session: Session, size_of: Callable[[str], tuple[int, int]] | None = None) -> list[Picture]:
    out = []
    for name, path, boxes in images(session):
        w, h = size_of(str(path)) if size_of else (0, 0)
        out.append(Picture(name, f"{session.key}/{name}", boxes, w * h / 1e6))
    return out


def run_once(pics: list[Picture], provider: Provider, params: Params, k: int, seed: int, keep_points: bool = False,
             size_px: float | None = None, step_px: float | None = None) -> dict:
    """One simulated user: K clicks on one picture of the session, then every picture of the session is scored."""
    clicked, clicks = clicks_for(pics, k, seed)
    p = plan(provider, clicked.id, clicks, params, seed, size_px, step_px)
    model = fit(provider, clicked.id, clicks, params, p, seed)
    rows = []
    for pic in pics:
        fm = provider(pic.id, params.engine, p.rung)
        pts, scores = detect(fm, model, params, p)
        s = score(pts, pic.boxes)
        row = {"name": pic.name, "tp": s.tp, "fp": s.fp, "fn": s.fn}
        if keep_points:
            row["points"] = np.round(pts, 1).tolist()
        rows.append(row)
    return {"k": k, "seed": seed, "clicked": clicked.name, "size_px": round(p.size_px, 2), "step_px": round(p.step_px, 2),
            "rung": p.rung, "pictures": rows}


def total(run: dict, skip_clicked: bool = False) -> Score:
    t = Score()
    for r in run["pictures"]:
        if skip_clicked and r["name"] == run["clicked"]:
            continue
        t = t + Score(r["tp"], r["fp"], r["fn"])
    return t


def summarise(runs: list[dict]) -> dict:
    """The runs of one session (all with the same K): the figures that go in the tables."""
    scores = [total(r) for r in runs]
    f1 = np.array([s.f1 for s in scores])
    ok = np.array([passes(s) for s in scores])
    return {
        "runs": len(runs),
        "f1_mean": float(f1.mean()), "f1_sd": float(f1.std()), "f1_min": float(f1.min()), "f1_max": float(f1.max()),
        "precision_mean": float(np.mean([s.precision for s in scores])),
        "recall_mean": float(np.mean([s.recall for s in scores])),
        "abs_count_error_mean": float(np.mean([abs(s.count_error) for s in scores])),
        "count_error_min": float(min(s.count_error for s in scores)),
        "count_error_max": float(max(s.count_error for s in scores)),
        "passed_seeds": int(ok.sum()),
        "f1_mean_without_clicked": float(np.mean([total(r, True).f1 for r in runs])),
    }
