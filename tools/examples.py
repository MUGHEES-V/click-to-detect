"""The two pictures of the README, drawn from the saved points of the held-out run. No network is run here.

    python tools/examples.py --held-out results/held_out.json --out media/

The rule was fixed in PROTOCOL.md before the run: the held-out session with the highest and the one with the lowest
mean F1 over seeds for the dino engine; seed 0; the first picture of the session. Each is a 960 x 540 cut-out around the
middle of the labelled plants, with the labels in white, the clicks as yellow rings and the detections as red dots.
The counts below are for the whole picture each cut-out comes from.
"""
import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from _common import DEFAULT_DATA

from clickdetect.dataset import read_image
from clickdetect.evaluate import centres, draw_clicks
from clickdetect.export import overlay
from clickdetect.harness import session_table, pictures_of
from clickdetect.match import score

W, H = 960, 540


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--held-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--engine", default="dino")
    args = ap.parse_args()
    held = Path(args.held_out)
    doc = json.loads(held.read_text(encoding="utf-8"))
    with gzip.open(held.with_name(held.stem + "_points.json.gz"), "rt", encoding="utf-8") as fh:
        points = json.load(fh)[args.engine]
    per = doc["engines"][args.engine]["headline"]["5"]["per_session"]
    ranked = sorted(per, key=lambda k: per[k]["f1_mean"])
    chosen = {"fails": ranked[0], "works": ranked[-1]}
    sessions, _ = session_table(Path(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, key in chosen.items():
        pics = pictures_of(sessions[key])
        first = pics[0]
        pts = np.asarray(points[key]["0"][first.name]).reshape(-1, 2)
        clicked = next(p for p in pics if p.name == doc["engines"][args.engine]["runs"][key][0]["clicked"])
        clicks = draw_clicks(clicked.boxes, 5, 0) if first.id == clicked.id else None
        bgr = read_image(sessions[key].folder / first.name)
        drawn = overlay(bgr, pts, clicks, first.boxes)
        cx, cy = np.median(first.boxes[:, 0] + first.boxes[:, 2] / 2), np.median(first.boxes[:, 1] + first.boxes[:, 3] / 2)
        x0 = int(np.clip(cx - W / 2, 0, max(0, bgr.shape[1] - W)))
        y0 = int(np.clip(cy - H / 2, 0, max(0, bgr.shape[0] - H)))
        ok, data = cv2.imencode(".jpg", drawn[y0:y0 + H, x0:x0 + W], [cv2.IMWRITE_JPEG_QUALITY, 88])
        assert ok
        data.tofile(str(out / f"{name}.jpg"))
        s = score(pts, first.boxes)
        info[name] = {"session": key, "picture": first.name, "labelled": len(first.boxes), "detected": len(pts), "right": s.tp,
                      "session_f1_mean_over_seeds": per[key]["f1_mean"]}
        print(f"{name}: {key} {first.name}: {len(first.boxes)} labelled, {len(pts)} detected, {s.tp} right")
    (out / "examples.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
