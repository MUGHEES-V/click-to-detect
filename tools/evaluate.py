"""Score the tool on one side of the split: every engine, K = 1, 3, 5, 10, 20, seeds 0 to 9.

    python tools/evaluate.py --split tune     --out results/tune.json
    python tools/evaluate.py --split held-out --out results/held_out.json

The settings come from clickdetect/frozen.json. The held-out side is meant to be run once, after that file
is committed (see PROTOCOL.md), so this tool refuses to overwrite an existing held-out result.
Detected points for K = 5 go to <out>_points.json.gz so that the example pictures can be drawn without a second run.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

from _common import DEFAULT_CACHE, DEFAULT_DATA, KS, REPORT_SEEDS, ROOT, environment, make_harness, parse_ints

from clickdetect.detect import Params
from clickdetect.evaluate import label_spacing
from clickdetect.harness import headline, session_spacing

FROZEN = ROOT / "clickdetect" / "frozen.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["tune", "held-out"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", default=str(FROZEN))
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--ks", default=",".join(map(str, KS)))
    args = ap.parse_args()
    out = Path(args.out)
    if args.split == "held-out" and out.exists():
        raise SystemExit(f"{out} exists. The held-out side is run once; see PROTOCOL.md.")

    seeds, ks = parse_ints(args.seeds), parse_ints(args.ks)
    frozen = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    h = make_harness(args.data, args.cache, limit_gb=12.0)
    keys = sorted(k for k, side in h.split.items() if side == args.split)
    assert all(h.split[k] == args.split for k in keys)
    print(f"{args.split}: {len(keys)} sessions, K {ks}, seeds {seeds}", flush=True)

    doc = {"split": args.split, "sessions": keys, "ks": ks, "seeds": seeds, "settings": frozen["engines"],
           "pictures": {k: len(h.pics(k)) for k in keys},
           "labelled": {k: int(sum(len(p.boxes) for p in h.pics(k))) for k in keys},
           "megapixels": {k: round(sum(p.megapixels for p in h.pics(k)), 3) for k in keys},
           "spacing_px": {k: round(session_spacing(h.pics(k)), 2) for k in keys},
           "engines": {}, "environment": environment()}
    points = {}
    for name, values in frozen["engines"].items():
        t0 = time.perf_counter()
        params = Params(**values)
        res = {key: [] for key in keys}
        for k in ks:       # one K at a time, so the cache never has to hold the pictures of every K at once
            tk = time.perf_counter()
            part = h.evaluate(keys, params, [k], seeds, workers=args.workers, keep_points=True)
            print(f"  {name} K={k}: {time.perf_counter() - tk:.0f} s", flush=True)
            for key, runs in part.items():
                res[key].extend(runs)
        points[name] = {}
        for key, runs in res.items():
            for r in runs:
                if r["k"] == 5:
                    points[name].setdefault(key, {})[str(r["seed"])] = {p["name"]: p["points"] for p in r["pictures"]}
                for p in r["pictures"]:
                    p.pop("points", None)
        doc["engines"][name] = {"params": values, "runs": res, "headline": {str(k): headline(res, k) for k in ks}}
        hd = doc["engines"][name]["headline"]["5"]
        print(f"{name}: K=5 passed per seed {hd['passed_per_seed']} (mean {hd['passed_mean']:.1f} of {hd['sessions']}), "
              f"F1 {hd['f1_mean_over_sessions']:.3f}, {time.perf_counter() - t0:.0f} s", flush=True)
    doc["extraction_timings"] = h.timings
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc) + "\n", encoding="utf-8", newline="\n")
    with gzip.open(out.with_name(out.stem + "_points.json.gz"), "wt", encoding="utf-8", newline="\n") as fh:
        json.dump(points, fh, separators=(",", ":"))
    print(f"cache now {h.cache.size_bytes() / 1e9:.2f} GB; written to {out}")


if __name__ == "__main__":
    main()
