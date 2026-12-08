"""Seconds per megapixel on this machine, for both engines, uncached. Run after the held-out result is committed.

    python tools/speed.py --out results/speed.json

For each held-out session: the clicked picture and the next one, K = 5, seed 0, frozen settings, models already loaded
(one warm-up call each), one process, 8 threads, nothing read from a cache. Timed separately:
  size       the size pass: features of the clicked picture at its own resolution, the classifier and the profile
  features   features of one picture at the final scale
  fit        the classifier on the clicked picture, once the features are there
  score      scoring one picture and finding its peaks, once the features are there
The seconds between the last click and the result, when features are already computed, are fit + score.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from _common import DEFAULT_DATA, ROOT, environment, make_harness

from clickdetect.dataset import read_image
from clickdetect.detect import SIZE_ENGINE, SIZE_RUNG, Params, detect, estimate_size, fit, plan
from clickdetect.evaluate import clicks_for
from clickdetect.features import extract
from clickdetect.harness import pictures_of


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", default=str(ROOT / "clickdetect" / "frozen.json"))
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    from clickdetect.backbones import build
    frozen = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    h = make_harness(args.data, "unused", backbones=False)
    keys = sorted(k for k, side in h.split.items() if side == "held-out")
    size_net = build(SIZE_ENGINE, args.threads)
    doc = {"environment": environment(), "threads": args.threads, "k": 5, "seed": 0, "engines": {}}
    for name, values in frozen["engines"].items():
        params = Params(**values)
        net = size_net if params.engine == SIZE_ENGINE else build(params.engine, args.threads)
        warm = read_image(h.path_of(h.pics(keys[0])[0].id))[:600, :900]
        for n in {size_net, net}:
            extract(n, warm, 0)
        rows = []
        for key in keys:
            pics = h.pics(key)
            clicked, clicks = clicks_for(pics, 5, 0)
            other = next(p for p in pics if p.id != clicked.id)
            img1, img2 = read_image(h.path_of(clicked.id)), read_image(h.path_of(other.id))
            mp1, mp2 = clicked.megapixels, other.megapixels

            def size_pass():
                fm = extract(size_net, img1, SIZE_RUNG)
                return estimate_size(fm, clicks, 0)

            size_px, t_size = timed(size_pass)
            p, _ = timed(lambda: plan(None, clicked.id, clicks, params, 0, size_px))
            fm1, t_feat1 = timed(lambda: extract(net, img1, p.rung))
            fm2, t_feat2 = timed(lambda: extract(net, img2, p.rung))
            provider = lambda pid, engine, rung: fm1  # noqa: E731
            model, t_fit = timed(lambda: fit(provider, clicked.id, clicks, params, p, 0))
            _, t_score = timed(lambda: detect(fm2, model, params, p))
            _, t_score1 = timed(lambda: detect(fm1, model, params, p))
            rows.append({"session": key, "megapixels_clicked": round(mp1, 3), "megapixels_other": round(mp2, 3), "rung": p.rung,
                         "cells_other": int(fm2.feats.shape[0] * fm2.feats.shape[1]),
                         "size_s": round(t_size, 3), "features_clicked_s": round(t_feat1, 3), "features_other_s": round(t_feat2, 3),
                         "fit_s": round(t_fit, 3), "score_other_s": round(t_score, 3),
                         "one_picture_end_to_end_s": round(t_size + t_feat1 + t_fit + t_score1, 3)})
            print(f"{name} {key}: size {t_size:.2f} s, features {t_feat2:.2f} s for {mp2:.1f} MP, fit {t_fit:.2f} s, score {t_score:.2f} s", flush=True)
        doc["engines"][name] = {"params": values, "rows": rows}
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
