"""Drawn fields and a fake backbone, so the tests need neither torch nor the dataset."""
import cv2
import numpy as np

SOIL = (92, 118, 142)      # BGR: a light brown
PLANT = (58, 150, 72)      # BGR: a leaf green
WEED = (150, 90, 60)       # BGR: a blue-brown patch that is not a plant


def field(width=960, height=400, radius=12, rows=(90, 220, 330), spacing=None, seed=0, padding=0, weeds=0):
    """Return (bgr, centres, boxes). Plants are discs on straight rows. Boxes are 2 * radius on a side."""
    rng = np.random.default_rng(seed)
    spacing = spacing or radius * 5
    img = np.empty((height, width, 3), np.float32)
    img[:] = SOIL
    img += rng.normal(0, 4, img.shape)
    centres = []
    for y0 in rows:
        for x in np.arange(radius * 3, width - radius * 3, spacing):
            centres.append((float(x + rng.uniform(-1, 1)), float(y0 + rng.uniform(-1, 1))))
    for x, y in centres:
        cv2.circle(img, (int(round(x)), int(round(y))), radius, PLANT, -1, cv2.LINE_AA)
    for _ in range(weeds):
        x, y = rng.uniform(40, width - 40), rng.uniform(30, 70)
        cv2.circle(img, (int(x), int(y)), radius, WEED, -1, cv2.LINE_AA)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if padding:
        img = cv2.copyMakeBorder(img, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    centres = np.asarray(centres) + padding
    boxes = np.column_stack([centres[:, 0] - radius, centres[:, 1] - radius, np.full(len(centres), 2.0 * radius),
                             np.full(len(centres), 2.0 * radius)])
    return img, centres, boxes


class FakeBackbone:
    """Colour averaged over each cell, plus the excess-green index. The same job as a backbone, without torch."""
    key = "fake"
    stride = 8
    max_cells = 10 ** 9
    tile = 64
    margin = 16

    def __init__(self, max_cells=10 ** 9):
        self.max_cells = max_cells
        self.calls = 0

    def __call__(self, bgr):
        self.calls += 1
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (w // self.stride, h // self.stride), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        b, g, r = small[..., 0], small[..., 1], small[..., 2]
        s = b + g + r + 1e-6
        exg = 2 * g / s - r / s - b / s
        return np.dstack([b, g, r, exg])


def live(images, backbone=None):
    """A provider over drawn pictures, in place of the one the command line builds."""
    from clickdetect.run import live_provider
    bb = backbone or FakeBackbone()
    return live_provider(images, lambda key: bb)
