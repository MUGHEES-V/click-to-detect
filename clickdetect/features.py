"""Feature maps: one descriptor per cell of a grid laid over the picture.

A backbone is anything that turns a picture whose sides are multiples of `stride` into an array of
shape (height / stride, width / stride, channels). This file knows nothing about torch. It handles
what surrounds the backbone: masking the black padding, resizing to a scale on a fixed ladder,
cutting a large picture into tiles so that it fits in memory, and keeping track of where each cell
sits in the original picture.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import cv2
import numpy as np

# Pixels at or below this level in all three channels count as padding (the cut-outs have pure black borders).
PAD_LEVEL = 8
# A cell is usable when less than this share of its footprint is padding.
PAD_SHARE = 0.5
# Scale ladder: scale = 2 ** (rung / RUNGS_PER_OCTAVE). Any scale chosen from the clicks is rounded to a rung.
RUNGS_PER_OCTAVE = 4
RUNG_MIN, RUNG_MAX = -14, 4


class Backbone(Protocol):
    """What the pipeline needs from a feature model."""
    key: str          # names the cache folder, for example "dino" or "shuffle-s2"
    stride: int       # picture pixels per cell at scale 1
    max_cells: int    # a picture with no more cells than this goes through whole, with no seams
    tile: int         # side of the core of a tile, in pixels (a multiple of stride)
    margin: int       # extra pixels read around a tile and then thrown away (a multiple of stride)

    def __call__(self, bgr: np.ndarray) -> np.ndarray: ...


@dataclass
class FeatureMap:
    feats: np.ndarray        # (rows, cols, channels)
    valid: np.ndarray        # (rows, cols) bool: False where the cell is mostly padding
    width: int               # of the original picture, in pixels
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.feats.shape[0], self.feats.shape[1]

    @property
    def cell_w(self) -> float:
        return self.width / self.feats.shape[1]

    @property
    def cell_h(self) -> float:
        return self.height / self.feats.shape[0]

    @property
    def cell(self) -> float:
        """Side of a cell in original pixels (mean of the two directions, which differ by a hair)."""
        return 0.5 * (self.cell_w + self.cell_h)

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """(row, column) of the cell holding the pixel position (x, y)."""
        r = int(np.clip(y / self.cell_h, 0, self.feats.shape[0] - 1))
        c = int(np.clip(x / self.cell_w, 0, self.feats.shape[1] - 1))
        return r, c

    def centre(self, row: float, col: float) -> tuple[float, float]:
        """Pixel position (x, y) of the centre of a cell. Fractional rows and columns are allowed."""
        return (col + 0.5) * self.cell_w, (row + 0.5) * self.cell_h


def rung_scale(rung: int) -> float:
    return 2.0 ** (rung / RUNGS_PER_OCTAVE)


def rung_for_step(step_px: float, stride: int) -> int:
    """The rung whose cells come closest to `step_px` original pixels on a side."""
    scale = stride / max(step_px, 1e-6)
    rung = int(round(RUNGS_PER_OCTAVE * np.log2(scale)))
    return int(np.clip(rung, RUNG_MIN, RUNG_MAX))


def pad_mask(bgr: np.ndarray) -> np.ndarray:
    return np.all(bgr <= PAD_LEVEL, axis=2)


def fill_padding(bgr: np.ndarray, pad: np.ndarray) -> np.ndarray:
    """Replace padding by the mean colour of the rest, so the backbone does not see a black border."""
    out = bgr.copy()
    if pad.any() and not pad.all():
        out[pad] = np.round(bgr[~pad].mean(axis=0)).astype(np.uint8)
    return out


def cell_validity(pad: np.ndarray, rows: int, cols: int) -> np.ndarray:
    share = cv2.resize(pad.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    return share < PAD_SHARE


def tile_apply(fn: Callable[[np.ndarray], np.ndarray], image: np.ndarray, stride: int, tile: int, margin: int) -> np.ndarray:
    """Apply `fn` to overlapping tiles of `image` and stitch the cores together.

    `image` has sides that are multiples of `stride`; so do `tile` and `margin`. Each tile is read with
    `margin` extra pixels on every side that has them, and only its core is kept, so the seams fall
    where a cell has full context. A picture smaller than one tile goes through in one call.
    """
    height, width = image.shape[:2]
    assert height % stride == 0 and width % stride == 0 and tile % stride == 0 and margin % stride == 0
    if height <= tile + 2 * margin and width <= tile + 2 * margin:
        return fn(image)
    out = None
    for y0 in range(0, height, tile):
        y1 = min(y0 + tile, height)
        a0, a1 = max(0, y0 - margin), min(height, y1 + margin)
        for x0 in range(0, width, tile):
            x1 = min(x0 + tile, width)
            b0, b1 = max(0, x0 - margin), min(width, x1 + margin)
            part = fn(image[a0:a1, b0:b1])
            if out is None:
                out = np.zeros((height // stride, width // stride, part.shape[2]), part.dtype)
            out[y0 // stride:y1 // stride, x0 // stride:x1 // stride] = \
                part[(y0 - a0) // stride:(y1 - a0) // stride, (x0 - b0) // stride:(x1 - b0) // stride]
    return out


def extract(backbone: Backbone, bgr: np.ndarray, rung: int) -> FeatureMap:
    """Describe a picture at the scale of `rung`. Cells come out about stride / scale pixels on a side."""
    height, width = bgr.shape[:2]
    scale = rung_scale(rung)
    cols = max(2, int(round(width * scale / backbone.stride)))
    rows = max(2, int(round(height * scale / backbone.stride)))
    pad = pad_mask(bgr)
    filled = fill_padding(bgr, pad)
    shrinking = cols * backbone.stride < width
    small = cv2.resize(filled, (cols * backbone.stride, rows * backbone.stride),
                       interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    if rows * cols <= backbone.max_cells:
        feats = backbone(small)
    else:
        feats = tile_apply(backbone, small, backbone.stride, backbone.tile, backbone.margin)
    return FeatureMap(feats.astype(np.float16), cell_validity(pad, rows, cols), width, height)
