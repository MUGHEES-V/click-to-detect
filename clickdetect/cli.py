"""Command line.

    clickdetect find picture.png [other.png ...] --clicks clicks.csv --out out/ [--engine dino|shuffle]

The clicks (a CSV of x, y pixel positions, 5 to 20 of them) are on the first picture. Every picture
named is searched. For each one, `out/` gets a CSV, a GeoJSON file and an overlay picture.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .dataset import read_image
from .export import find_world_file, overlay, read_world_file, write_csv, write_geojson
from .run import ENGINE_ALIASES, find, params_for, read_clicks


def find_cmd(args) -> int:
    from .backbones import build
    paths = [Path(p) for p in args.pictures]
    clicks = read_clicks(Path(args.clicks))
    params = params_for(args.engine, Path(args.settings) if args.settings else None)
    if args.step is not None:
        params = params.with_(step=args.step)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    found, plan = find(paths, clicks, params, lambda key: build(key, args.threads))
    seconds = time.perf_counter() - t0
    print(f"{len(clicks)} clicks; plant size about {plan.size_px:.0f} px; one cell every {plan.step_px:.0f} px ({params.engine})")
    megapixels = 0.0
    for path, f in zip(paths, found):
        bgr = read_image(path)
        megapixels += bgr.shape[0] * bgr.shape[1] / 1e6
        world_path = find_world_file(path)
        world = read_world_file(world_path) if world_path else None
        stem = path.stem
        write_csv(out / f"{stem}.csv", f.points, f.scores, world)
        write_geojson(out / f"{stem}.geojson", f.points, f.scores, world, args.crs)
        ok, data = cv2.imencode(".jpg", overlay(bgr, f.points, clicks if path == paths[0] else None), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            data.tofile(str(out / f"{stem}_overlay.jpg"))
        where = f"map, from {world_path.name}" if world else "pixels"
        print(f"{path.name}: {len(f.points)} detections ({where})")
    print(f"{seconds:.1f} s for {megapixels:.1f} megapixels, models included; written to {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="clickdetect", description="Find every plant like the ones you clicked.")
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("find", help="search pictures for plants like the clicked ones")
    f.add_argument("pictures", nargs="+", help="the first picture holds the clicks")
    f.add_argument("--clicks", required=True, help="CSV with x, y pixel positions on the first picture")
    f.add_argument("--out", required=True)
    f.add_argument("--engine", choices=ENGINE_ALIASES, default="dino")
    f.add_argument("--settings", help="a settings file other than the frozen one")
    f.add_argument("--step", type=float, help="cell side in plant sizes, instead of the frozen value")
    f.add_argument("--crs", help="name of the coordinate system, written into the GeoJSON file")
    f.add_argument("--threads", type=int, default=8)
    f.set_defaults(fn=find_cmd)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
