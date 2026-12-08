"""The UAVmulticrop dataset (David et al., 2021; Zenodo record 4890370, CC BY 4.0) and the split used here."""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CROPS = ("maize", "sugarbeet", "sunflower")


def plain(text: str) -> str:
    """ASCII form of a name, so that sorting and file names do not depend on accents."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


@dataclass(frozen=True)
class Session:
    crop: str
    name: str            # the folder name, for example 2_blois_2019_1
    folder: Path
    labels: Path

    @property
    def stage(self) -> int:
        """The first number of the name. In the labels, plants get larger as it goes from 1 to 3."""
        return int(self.name.split("_")[0])

    @property
    def site(self) -> str:
        """The name without its first number and without the year and flight number at the end."""
        return plain("_".join(self.name.split("_")[1:-2]))

    @property
    def key(self) -> str:
        return f"{self.crop}/{plain(self.name)}"


def sessions(root: Path) -> list[Session]:
    """Every session under the unpacked dataset folder (the one that holds maize/, sugarbeet/, sunflower/)."""
    root = Path(root)
    out = []
    for crop in CROPS:
        for labels in sorted((root / crop).glob("*.json"), key=lambda p: plain(p.stem)):
            out.append(Session(crop, labels.stem, labels.with_suffix(""), labels))
    return out


def split_of(all_sessions: list[Session]) -> dict[str, str]:
    """The split, decided from names alone and before any result existed.

    Within each crop the site names are sorted alphabetically. Sites at positions 0, 2, 4, ... are
    for tuning and sites at positions 1, 3, 5, ... are held out. Every session of a site goes the
    same way, so no held-out session comes from a field that was tuned on.
    """
    out = {}
    for crop in CROPS:
        sites = sorted({s.site for s in all_sessions if s.crop == crop})
        side = {site: ("tune" if i % 2 == 0 else "held-out") for i, site in enumerate(sites)}
        for s in all_sessions:
            if s.crop == crop:
                out[s.key] = side[s.site]
    return out


def read_image(path: Path) -> np.ndarray:
    """Read a picture as BGR. Goes through a byte buffer because OpenCV cannot open accented paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"could not read {path}")
    return image


def images(session: Session):
    """Yield (file name, path, boxes) for each picture of a session. Boxes are N x 4: x, y, width, height."""
    data = json.loads(session.labels.read_text(encoding="utf-8"))
    by_image: dict[int, list] = {}
    for a in data["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a["bbox"])
    for im in sorted(data["images"], key=lambda i: i["file_name"]):
        boxes = np.asarray(by_image.get(im["id"], []), dtype=np.float64).reshape(-1, 4)
        yield im["file_name"], session.folder / im["file_name"], boxes
