"""Draw the first picture of tuning sessions with the detections of one simulated user, to see why a session fails.

    python tools/look.py --engine dino --settings results/tuning_dino.json --sessions maize/1_selommes_2019_1 --out folder/

Tuning sessions only: the tool refuses a held-out session. Each picture is a 1600 x 900 cut-out around the middle of the labelled plants.
White boxes are labels, yellow rings the clicks, red dots the detections.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from _common import DEFAULT_CACHE, DEFAULT_DATA, make_harness

from clickdetect.dataset import read_image
from clickdetect.detect import Params
from clickdetect.evaluate import clicks_for, total
from clickdetect.export import overlay


def cutout(drawn, boxes, w, h):
    cx, cy = np.median(boxes[:, 0] + boxes[:, 2] / 2), np.median(boxes[:, 1] + boxes[:, 3] / 2)
    x0 = int(np.clip(cx - w / 2, 0, max(0, drawn.shape[1] - w)))
    y0 = int(np.clip(cy - h / 2, 0, max(0, drawn.shape[0] - h)))
    return drawn[y0:y0 + h, x0:x0 + w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["dino", "shuffle"])
    ap.add_argument("--settings", required=True, help="a tuning result (its chosen settings) or a frozen file")
    ap.add_argument("--sessions", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    args = ap.parse_args()
    doc = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    values = doc["chosen"]["params"] if "chosen" in doc else doc["engines"][args.engine]
    params = Params(**values)
    h = make_harness(args.data, args.cache)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for key in args.sessions:
        if h.split[key] != "tune":
            raise SystemExit(f"{key} is not a tuning session")
        res = h.evaluate([key], params, [5], [args.seed], workers=1, keep_points=True)
        run = res[key][0]
        pics = h.pics(key)
        clicked, clicks = clicks_for(pics, 5, args.seed)
        first = pics[0]
        pts = np.asarray(run["pictures"][0]["points"]).reshape(-1, 2)
        drawn = overlay(read_image(h.path_of(first.id)), pts, clicks if first.id == clicked.id else None, first.boxes)
        out = Path(args.out) / f"{key.replace('/', '_')}_{args.engine}.jpg"
        ok, data = cv2.imencode(".jpg", cutout(drawn, first.boxes, 1600, 900), [cv2.IMWRITE_JPEG_QUALITY, 85])
        data.tofile(str(out))
        s = total(run)
        print(f"{key}: F1 {s.f1:.3f} P {s.precision:.3f} R {s.recall:.3f} count {s.count_error:+.1%}; size {run['size_px']} px, step {run['step_px']} px -> {out}")


if __name__ == "__main__":
    main()
