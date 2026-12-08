"""What the evaluation tools share: the pictures of a session, the plan of every simulated user, the feature
cache, and a parallel run of many simulated users. No torch in here: the backbone arrives as a function.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .cache import FeatureCache
from .dataset import Session, images, read_image, sessions, split_of
from .detect import SIZE_ENGINE, SIZE_RUNG, Params, estimate_size, rung_of
from .evaluate import Picture, clicks_for, passes, run_once, summarise, total
from .features import extract


def session_table(data_root: Path) -> tuple[dict[str, Session], dict[str, str]]:
    everything = sessions(Path(data_root))
    return {s.key: s for s in everything}, split_of(everything)


def pictures_of(session: Session) -> list[Picture]:
    """The pictures of a session with their boxes and sizes (the sizes come from the label file)."""
    data = json.loads(session.labels.read_text(encoding="utf-8"))
    size = {im["file_name"]: (im["width"], im["height"]) for im in data["images"]}
    out = []
    for name, _, boxes in images(session):
        w, h = size[name]
        out.append(Picture(name, f"{session.key}/{name}", boxes, w * h / 1e6))
    return out


class Harness:
    def __init__(self, data_root: Path, cache_root: Path, build_backbone: Callable[[str], object] | None = None,
                 cache_limit_gb: float | None = None):
        self.cache_limit_gb = cache_limit_gb
        self.data_root = Path(data_root)
        self.cache = FeatureCache(cache_root)
        self.sessions, self.split = session_table(self.data_root)
        self.build_backbone = build_backbone
        self._backbones: dict = {}
        self.timings: list[dict] = []
        self._pics: dict[str, list[Picture]] = {}
        self._sizes_path = Path(cache_root) / "sizes.json"
        self._sizes: dict = json.loads(self._sizes_path.read_text()) if self._sizes_path.exists() else {}

    # ---------- pictures ----------

    def pics(self, key: str) -> list[Picture]:
        if key not in self._pics:
            self._pics[key] = pictures_of(self.sessions[key])
        return self._pics[key]

    def path_of(self, picture_id: str) -> Path:
        key, name = picture_id.rsplit("/", 1)
        return self.sessions[key].folder / name

    # ---------- extraction ----------

    def ensure(self, wanted: set[tuple[str, str, int]], quiet: bool = False) -> None:
        """Extract and store every (picture id, engine, rung) that is not in the cache. One picture is read once."""
        missing = sorted(w for w in wanted if not self.cache.has(*w))
        if not missing:
            return
        if self.cache_limit_gb:
            gone = self.cache.evict(wanted, int(self.cache_limit_gb * 1e9))
            if gone:
                print(f"  cache over {self.cache_limit_gb} GB: removed {gone} files not needed now", flush=True)
        by_picture: dict[str, list] = {}
        for pid, engine, rung in missing:
            by_picture.setdefault(pid, []).append((engine, rung))
        t_all = time.perf_counter()
        for n, (pid, todo) in enumerate(by_picture.items(), start=1):
            bgr = read_image(self.path_of(pid))
            mp = bgr.shape[0] * bgr.shape[1] / 1e6
            for engine, rung in todo:
                if engine not in self._backbones:
                    self._backbones[engine] = self.build_backbone(engine)
                t0 = time.perf_counter()
                fm = extract(self._backbones[engine], bgr, rung)
                seconds = time.perf_counter() - t0
                self.cache.store(pid, engine, rung, fm)
                self.timings.append({"picture": pid, "engine": engine, "rung": rung, "megapixels": round(mp, 3),
                                     "seconds": round(seconds, 3), "cells": int(fm.feats.shape[0] * fm.feats.shape[1])})
            if not quiet and (n % 10 == 0 or n == len(by_picture)):
                print(f"  extracted {n} of {len(by_picture)} pictures, {time.perf_counter() - t_all:.0f} s, "
                      f"cache {self.cache.size_bytes() / 1e9:.2f} GB", flush=True)

    # ---------- plant size of every simulated user ----------

    def sizes(self, keys: list[str], ks: list[int], seeds: list[int]) -> dict[str, float]:
        """Plant size in pixels for every (session, K, seed). Does not depend on the settings, so it is kept on disk."""
        need = [(key, k, s) for key in keys for k in ks for s in seeds if f"{key}|{k}|{s}" not in self._sizes]
        if need:
            self.ensure({(clicked.id, SIZE_ENGINE, SIZE_RUNG) for key in {n[0] for n in need}
                         for clicked in [clicks_for(self.pics(key), 1, 0)[0]]}, quiet=True)
            provider = self.cache.provider()
            for key, k, s in need:
                clicked, clicks = clicks_for(self.pics(key), k, s)
                self._sizes[f"{key}|{k}|{s}"] = float(estimate_size(provider(clicked.id, SIZE_ENGINE, SIZE_RUNG), clicks, s))
            self._sizes_path.parent.mkdir(parents=True, exist_ok=True)
            self._sizes_path.write_text(json.dumps(self._sizes))
        return {f"{key}|{k}|{s}": self._sizes[f"{key}|{k}|{s}"] for key in keys for k in ks for s in seeds}

    def required(self, keys: list[str], params: Params, ks: list[int], seeds: list[int],
                 steps: dict[str, float] | None = None) -> set[tuple[str, str, int]]:
        sizes = self.sizes(keys, ks, seeds)
        out = set()
        for key in keys:
            for k in ks:
                for s in seeds:
                    step = steps[key] if steps else params.step * sizes[f"{key}|{k}|{s}"]
                    rung = rung_of(params.engine, step)
                    out.update((p.id, params.engine, rung) for p in self.pics(key))
        return out

    # ---------- running ----------

    def evaluate(self, keys: list[str], params: Params, ks: list[int], seeds: list[int], workers: int = 4,
                 keep_points: bool = False, extract_missing: bool = True,
                 steps: dict[str, float] | None = None) -> dict[str, list[dict]]:
        """Simulated users on the given sessions. Returns {session key: [run, ...]}.
        `steps` ({session key: cell side in pixels}) overrides the step for the stride analysis."""
        sizes = self.sizes(keys, ks, seeds)
        if extract_missing:
            self.ensure(self.required(keys, params, ks, seeds, steps))
        jobs = [(str(self.data_root), str(self.cache.root), key, params.to_dict(), ks, [s], sizes, keep_points, steps)
                for key in keys for s in seeds]
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                outputs = list(pool.map(_job, jobs))
        else:
            outputs = [_job(j) for j in jobs]
        results: dict[str, list[dict]] = {key: [] for key in keys}
        for (key, runs) in outputs:
            results[key].extend(runs)
        return results


def _job(args):
    data_root, cache_root, key, params, ks, seeds, sizes, keep_points, steps = args
    sessions_, _ = session_table(Path(data_root))
    pics = pictures_of(sessions_[key])
    provider = FeatureCache(Path(cache_root)).provider()
    p = Params(**params)
    runs = []
    for k in ks:
        for s in seeds:
            t0 = time.perf_counter()
            run = run_once(pics, provider, p, k, s, keep_points, size_px=sizes[f"{key}|{k}|{s}"],
                           step_px=steps[key] if steps else None)
            run["seconds"] = round(time.perf_counter() - t0, 3)
            runs.append(run)
    return key, runs


def session_spacing(pics: list[Picture]) -> float:
    """Median over a session's pictures of the label spacing. For analysis only."""
    from .evaluate import label_spacing
    return float(np.nanmedian([label_spacing(p.boxes) for p in pics]))


def cpu_name() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        import platform
        return platform.processor() or "unknown"


# ---------- numbers from the runs ----------

def at_k(results: dict[str, list[dict]], k: int) -> dict[str, list[dict]]:
    return {key: [r for r in runs if r["k"] == k] for key, runs in results.items()}


def headline(results: dict[str, list[dict]], k: int) -> dict:
    """The figures that sum up one K over all sessions and seeds.

    passed_per_seed  how many sessions pass on each seed (every session is scored on every seed)
    session_f1       F1 of each session averaged over the seeds, then averaged over sessions
    """
    sub = at_k(results, k)
    seeds = sorted({r["seed"] for runs in sub.values() for r in runs})
    by_seed = {s: [r for runs in sub.values() for r in runs if r["seed"] == s] for s in seeds}
    per_seed = [sum(1 for r in by_seed[s] if passes(total(r))) for s in seeds]
    f1_per_seed = [float(np.mean([total(r).f1 for r in by_seed[s]])) for s in seeds]
    per_session = {key: summarise(runs) for key, runs in sub.items() if runs}
    return {
        "k": k, "sessions": len(per_session), "seeds": len(seeds),
        "passed_per_seed": per_seed,
        "passed_mean": float(np.mean(per_seed)), "passed_min": int(min(per_seed)), "passed_max": int(max(per_seed)),
        "sessions_passing_every_seed": sum(1 for v in per_session.values() if v["passed_seeds"] == v["runs"]),
        "f1_mean_over_sessions": float(np.mean(f1_per_seed)), "f1_sd_over_seeds": float(np.std(f1_per_seed)),
        "per_session": per_session,
    }
