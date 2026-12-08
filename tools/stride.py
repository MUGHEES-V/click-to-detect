"""The stride question, on the tuning sessions only: how does F1 depend on the cell side divided by the plant spacing?

    python tools/stride.py --out results/stride.json

The spacing is the median distance from a labelled plant to its nearest labelled neighbour, per session. It is read
from the labels for this analysis and is never given to the tool. The cell side is set to rho times that spacing,
rho in the grid below; the plant size, the classifier and every other setting are as frozen. K = 5, seeds 0 to 9.
"""
import argparse
import json
from pathlib import Path

from _common import DEFAULT_CACHE, DEFAULT_DATA, REPORT_SEEDS, ROOT, environment, make_harness

from clickdetect.detect import Params
from clickdetect.harness import headline, session_spacing

RHO = [1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", default=str(ROOT / "clickdetect" / "frozen.json"))
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    frozen = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    h = make_harness(args.data, args.cache, limit_gb=12.0)
    keys = sorted(k for k, side in h.split.items() if side == "tune")
    assert all(h.split[k] == "tune" for k in keys)
    spacing = {k: session_spacing(h.pics(k)) for k in keys}
    doc = {"sessions": keys, "seeds": REPORT_SEEDS, "k": 5, "rho": RHO, "spacing_px": spacing, "engines": {}, "environment": environment()}
    for name, values in frozen["engines"].items():
        params = Params(**values)
        rows = []
        for rho in RHO:
            res = h.evaluate(keys, params, [5], REPORT_SEEDS, workers=args.workers, steps={k: rho * spacing[k] for k in keys})
            hd = headline(res, 5)
            rows.append({"rho": rho, "f1": hd["f1_mean_over_sessions"], "f1_sd_over_seeds": hd["f1_sd_over_seeds"],
                         "passed_mean": hd["passed_mean"], "passed_min": hd["passed_min"], "passed_max": hd["passed_max"],
                         "per_session_f1": {k: v["f1_mean"] for k, v in hd["per_session"].items()}})
            print(f"{name} rho {rho:.3f}: F1 {hd['f1_mean_over_sessions']:.3f}, passed {hd['passed_mean']:.1f}", flush=True)
        doc["engines"][name] = rows
        # What the frozen setting does by itself, for reference: the cell side over the spacing it ended up with.
        res = h.evaluate(keys, params, [5], REPORT_SEEDS, workers=args.workers)
        ratios = [r["step_px"] / spacing[k] for k, runs in res.items() for r in runs]
        doc.setdefault("own_ratio", {})[name] = {"median": sorted(ratios)[len(ratios) // 2], "min": min(ratios), "max": max(ratios)}
    out = Path(args.out)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"cache {h.cache.size_bytes() / 1e9:.2f} GB; written to {out}")


if __name__ == "__main__":
    main()
