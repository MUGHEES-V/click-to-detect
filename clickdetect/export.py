"""Write the detections out: a CSV, GeoJSON points and an overlay picture. World files are read as in exg-plant-counter."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

WORLD_FILE_ENDINGS = (".pgw", ".pngw", ".jgw", ".jpgw", ".tfw", ".tifw", ".wld")


def read_world_file(path: Path) -> tuple[float, float, float, float, float, float]:
    """Read the six numbers of a world file: A, D, B, E, C, F.

    map_x = A * column + B * row + C and map_y = D * column + E * row + F, where (column, row) is the
    centre of a pixel and the centre of the top-left pixel is (0, 0).
    """
    numbers = [float(line.replace(",", ".")) for line in Path(path).read_text().split()]
    if len(numbers) != 6:
        raise ValueError(f"{path}: a world file has six numbers, this one has {len(numbers)}")
    a, d, b, e, c, f = numbers
    return a, d, b, e, c, f


def find_world_file(image: Path) -> Path | None:
    image = Path(image)
    for ending in WORLD_FILE_ENDINGS:
        candidate = image.with_suffix(ending)
        if candidate.exists():
            return candidate
    return None


def to_map(points: np.ndarray, world) -> np.ndarray:
    """Pixel coordinates to map coordinates.

    Detections use the same convention as a world file: x runs right, y runs down, and the centre of
    the top-left pixel is (0, 0).
    """
    a, d, b, e, c, f = world
    col, row = points[:, 0], points[:, 1]
    return np.column_stack([a * col + b * row + c, d * col + e * row + f])


def write_csv(path: Path, points: np.ndarray, scores: np.ndarray, world=None) -> None:
    mapped = to_map(points, world) if world is not None else None
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["id", "x_px", "y_px", "score"] + (["map_x", "map_y"] if world is not None else []))
        for i, ((x, y), s) in enumerate(zip(points, scores)):
            row = [i + 1, f"{x:.2f}", f"{y:.2f}", f"{s:.3f}"]
            if mapped is not None:
                row += [repr(float(mapped[i, 0])), repr(float(mapped[i, 1]))]
            w.writerow(row)


def write_geojson(path: Path, points: np.ndarray, scores: np.ndarray, world=None, crs: str | None = None) -> None:
    """One point per detection. With a world file the coordinates are map coordinates; without one they are
    pixels with y pointing up (so the layer is not mirrored in a GIS) and the file says so."""
    if world is not None:
        coords = to_map(points, world)
    else:
        coords = np.column_stack([points[:, 0], -points[:, 1]])
    out = {
        "type": "FeatureCollection",
        "name": "detections",
        "coordinates": "map" if world is not None else "pixel, y up",
        "features": [
            {"type": "Feature", "properties": {"id": i + 1, "score": round(float(s), 3)},
             "geometry": {"type": "Point", "coordinates": [float(c[0]), float(c[1])]}}
            for i, (c, s) in enumerate(zip(coords, scores))
        ],
    }
    if crs:
        out["crs"] = {"type": "name", "properties": {"name": crs}}
    Path(path).write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")


def overlay(bgr: np.ndarray, points: np.ndarray, clicks: np.ndarray | None = None, boxes: np.ndarray | None = None) -> np.ndarray:
    """The picture with each detection as a red dot, the clicks as yellow rings and the labelled boxes, if given, in white."""
    out = bgr.copy()
    if boxes is not None:
        for x, y, w, h in np.asarray(boxes).reshape(-1, 4):
            cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (255, 255, 255), 1)
    r = max(2, int(round(min(out.shape[:2]) / 250)))
    for x, y in np.asarray(points).reshape(-1, 2):
        cv2.circle(out, (int(round(x)), int(round(y))), r + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (int(round(x)), int(round(y))), r, (0, 0, 255), -1, cv2.LINE_AA)
    if clicks is not None:
        for x, y in np.asarray(clicks).reshape(-1, 2):
            cv2.circle(out, (int(round(x)), int(round(y))), 3 * r, (0, 255, 255), 2, cv2.LINE_AA)
    return out
