"""Run the tool on real pictures with a live backbone: what the command line uses."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .dataset import read_image
from .detect import SIZE_ENGINE, Params, Plan, Provider, detect, fit, plan
from .features import FeatureMap, extract

FROZEN_FILE = Path(__file__).with_name("frozen.json")
ENGINE_ALIASES = ("dino", "shuffle")


def read_clicks(path: Path) -> np.ndarray:
    """Pixel positions from a CSV with two columns, x and y. A header row is allowed. Extra columns are ignored."""
    points = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            try:
                points.append((float(row[0]), float(row[1])))
            except ValueError:
                if points:
                    raise ValueError(f"{path}: not a number in {row!r}") from None
    if not points:
        raise ValueError(f"{path}: no clicks found")
    return np.asarray(points, dtype=np.float64)


def params_for(engine: str, frozen: Path | None = None) -> Params:
    """The frozen settings of an engine ("dino" or "shuffle"), or the defaults if no settings file exists."""
    frozen = Path(frozen) if frozen else FROZEN_FILE
    if frozen.exists():
        return Params.load(frozen, engine)
    return Params(engine="dino" if engine == "dino" else "shuffle-s2")


@dataclass
class Found:
    name: str
    points: np.ndarray
    scores: np.ndarray
    seconds: float


def live_provider(images: dict[str, np.ndarray], build: Callable[[str], object]) -> Provider:
    backbones: dict = {}
    memo: dict = {}

    def get(picture: str, engine: str, rung: int) -> FeatureMap:
        key = (picture, engine, rung)
        if key not in memo:
            if engine not in backbones:
                backbones[engine] = build(engine)
            memo[key] = extract(backbones[engine], images[picture], rung)
        return memo[key]
    return get


def find(paths: list[Path], clicks: np.ndarray, params: Params, build: Callable[[str], object], seed: int = 0) -> tuple[list[Found], Plan]:
    """Clicks refer to the first picture. Every picture in `paths` is searched with what was learned from them."""
    images = {str(p): read_image(Path(p)) for p in paths}
    ids = [str(p) for p in paths]
    provider = live_provider(images, build)
    t0 = time.perf_counter()
    p = plan(provider, ids[0], clicks, params, seed)
    model = fit(provider, ids[0], clicks, params, p, seed)
    t_fit = time.perf_counter() - t0
    out = []
    for path, pid in zip(paths, ids):
        t1 = time.perf_counter()
        pts, scores = detect(provider(pid, params.engine, p.rung), model, params, p)
        out.append(Found(Path(path).name, pts, scores, time.perf_counter() - t1 + (t_fit if pid == ids[0] else 0.0)))
    return out, p
