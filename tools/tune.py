"""Pick the settings of one engine on the tuning sessions. The held-out sessions are never opened here.

    python tools/tune.py --engine dino --out results/tuning_dino.json

Coordinate search: one setting at a time over its grid, best value kept, two rounds at most.
The score is the F1 of each tuning session, averaged over seeds 100, 101, 102 (K = 5) and then over the
16 sessions. The grid below is the one in PROTOCOL.md. Every evaluation is written to the log as it
finishes, and a second start continues from the log.
"""
import argparse
import json
import time
from pathlib import Path

from _common import DEFAULT_CACHE, DEFAULT_DATA, TUNING_SEEDS, environment, make_harness

from clickdetect.detect import Params
from clickdetect.harness import headline

GRID = {
    "engine": {"dino": ["dino"], "shuffle": ["shuffle-s2", "shuffle-s3"]},
    "step": [0.2, 0.3, 0.45, 0.65, 0.9],
    "thr": [0.15, 0.3, 0.5, 0.7],
    "nms": [0.4, 0.6, 0.8, 1.0],
    "lam": [0.001, 0.01, 0.1, 1.0],
    "neg": ["random", "far"],
    "spread": [0.0, 0.15, 0.3],
    "smooth": [0.0, 0.7, 1.2],
}
ORDER = ["engine", "step", "thr", "nms", "lam", "neg", "spread", "smooth"]
START = {"dino": Params(engine="dino"), "shuffle": Params(engine="shuffle-s2")}
ROUNDS = 2
K = 5
# Second stage, written into PROTOCOL.md before the freeze: the first search ended with several settings on the edge of
# its grid, so these values beyond the edge are added, and the settings named here are searched again from the chosen point.
# The step is not extended: see PROTOCOL.md.
EXTENSION = {"lam": [3.0, 10.0], "nms": [1.3, 1.6], "spread": [0.5]}
EXTENSION_ORDER = ["lam", "nms", "spread", "thr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["dino", "shuffle"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extend", action="store_true", help="second stage: search the extended grid from the chosen point")
    args = ap.parse_args()

    h = make_harness(args.data, args.cache, limit_gb=5.5)
    keys = sorted(k for k, side in h.split.items() if side == "tune")
    assert len(keys) == 16 and all(h.split[k] == "tune" for k in keys)
    out = Path(args.out)
    log = json.loads(out.read_text(encoding="utf-8"))["log"] if out.exists() else []
    seen = {json.dumps(e["params"], sort_keys=True): e for e in log}
    print(f"{args.engine}: {len(keys)} tuning sessions, {len(seen)} evaluations in the log", flush=True)

    def save(chosen=None):
        doc = {"engine": args.engine, "k": K, "seeds": TUNING_SEEDS, "sessions": keys, "grid": GRID, "order": ORDER,
               "rounds": ROUNDS, "log": log, "environment": environment()}
        if chosen is not None:
            doc["chosen"] = chosen
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")

    def value_of(params: Params) -> float:
        tag = json.dumps(params.to_dict(), sort_keys=True)
        if tag not in seen:
            t0 = time.perf_counter()
            res = h.evaluate(keys, params, [K], TUNING_SEEDS, workers=args.workers)
            hd = headline(res, K)
            entry = {"params": params.to_dict(), "f1": hd["f1_mean_over_sessions"], "passed_mean": hd["passed_mean"],
                     "seconds": round(time.perf_counter() - t0, 1), "cache_gb": round(h.cache.size_bytes() / 1e9, 2)}
            seen[tag] = entry
            log.append(entry)
            save()
            print(f"  F1 {entry['f1']:.4f}  passed {entry['passed_mean']:.1f}  {entry['seconds']} s  cache {entry['cache_gb']} GB  {tag}", flush=True)
            assert entry["cache_gb"] < 15, "cache over 15 GB"
        return seen[tag]["f1"]

    first = json.loads(out.read_text(encoding="utf-8")).get("chosen") if out.exists() else None
    order = ORDER
    grid = dict(GRID)
    if args.extend:
        assert first, "run the first stage before --extend"
        cur = Params(**first["params"])
        order = EXTENSION_ORDER
        grid.update({n: sorted(set(GRID[n]) | set(v)) for n, v in EXTENSION.items()})
    else:
        cur = START[args.engine]
    best = value_of(cur)
    # The extension stage is capped for cost: DINO ran two rounds, the fast engine runs one pass (see PROTOCOL.md).
    rounds = 1 if (args.extend and args.engine == "shuffle") else ROUNDS
    for rnd in range(rounds):
        changed = False
        for name in order:
            values = grid[name][args.engine] if name == "engine" else grid[name]
            winner, winner_value = cur, best
            for v in values:
                cand = cur.with_(**{name: v})
                val = value_of(cand)
                if val > winner_value + 1e-9:
                    winner, winner_value = cand, val
            if winner != cur:
                print(f"round {rnd + 1}: {name} -> {getattr(winner, name)} (F1 {winner_value:.4f})", flush=True)
                cur, best, changed = winner, winner_value, True
        if not changed:
            break
    if args.extend:
        save(first)
        doc = json.loads(out.read_text(encoding="utf-8"))
        doc["extension"] = {"grid": EXTENSION, "order": EXTENSION_ORDER, "start": first}
        doc["chosen"] = {"params": cur.to_dict(), "f1": best}
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    else:
        save({"params": cur.to_dict(), "f1": best})
    print("chosen:", cur.to_dict(), f"F1 {best:.4f}")


if __name__ == "__main__":
    main()
