"""A folder of feature maps on disk, one file per (picture, engine, rung). Used by the evaluation tools, never by `find`."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import plain
from .features import FeatureMap


class FeatureCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, picture: str, engine: str, rung: int) -> Path:
        name = plain(picture).replace("/", "__").replace("\\", "__")
        return self.root / engine / f"{name}__r{rung}.npz"

    def has(self, picture: str, engine: str, rung: int) -> bool:
        return self.path(picture, engine, rung).exists()

    def store(self, picture: str, engine: str, rung: int, fm: FeatureMap) -> None:
        p = self.path(picture, engine, rung)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, feats=fm.feats, valid=fm.valid, size=np.array([fm.width, fm.height]))
        tmp.replace(p)

    def load(self, picture: str, engine: str, rung: int) -> FeatureMap:
        with np.load(self.path(picture, engine, rung)) as z:
            w, h = (int(v) for v in z["size"])
            return FeatureMap(z["feats"], z["valid"], w, h)

    def provider(self):
        """A provider that only reads. A missing file is an error, so a run never silently skips a picture."""
        memo: dict = {}

        def get(picture: str, engine: str, rung: int) -> FeatureMap:
            key = (picture, engine, rung)
            if key not in memo:
                memo[key] = self.load(picture, engine, rung)
            return memo[key]
        return get

    def size_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file()) if self.root.exists() else 0

    def evict(self, keep: set, limit_bytes: int, protect_engines: tuple = ()) -> int:
        """Delete files not named in `keep` ((picture, engine, rung) triples), oldest first, until the folder is under the limit."""
        wanted = {self.path(*k) for k in keep}
        files = [f for f in self.root.rglob("*.npz") if f not in wanted]
        files.sort(key=lambda f: f.stat().st_mtime)
        size, removed = self.size_bytes(), 0
        for f in files:
            if size <= limit_bytes:
                break
            if f.parent.name in protect_engines:
                continue
            size -= f.stat().st_size
            f.unlink()
            removed += 1
        return removed
