"""Print every table and every number quoted in the README from the result files, so nothing is typed by hand.

    python tools/tables.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clickdetect.detect import MAX_RUNG, STRIDES  # noqa: E402
from clickdetect.evaluate import total  # noqa: E402
from clickdetect.features import rung_scale  # noqa: E402

R = ROOT / "results"
ENGINES = ("dino", "shuffle")
NAMES = {"dino": "DINOv2 ViT-S/14", "shuffle": "ShuffleNetV2 x0.5"}


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def mark(r):
    return "pass" if r["pass"] else "**fail**"


def per_engine(doc, engine):
    return doc["engines"][engine]


def headline_row(label, doc, base):
    cells = [label, str(len(doc["sessions"])), str(sum(doc["pictures"].values())), f"{sum(doc['labelled'].values()):,}"]
    for e in ENGINES:
        h = per_engine(doc, e)["headline"]["5"]
        cells.append(f"{h['passed_mean']:.1f} of {h['sessions']} ({h['passed_min']} to {h['passed_max']})")
    for variant in ("index", "index_and_rows"):
        b = base["variants"][variant]["summary"]
        cells.append(f"{b['passed']} of {b['sessions']}")
    return "| " + " | ".join(cells) + " |"


def summary_table(held, tune, bheld, btune):
    print("| | Sessions | Pictures | Plants | DINOv2: sessions that pass per seed | ShuffleNetV2: sessions that pass per seed | Index: sessions that pass | Index and rows: sessions that pass |")
    print("|---|--:|--:|--:|--:|--:|--:|--:|")
    for label, doc, base in (("Held-out sessions", held, bheld), ("Tuning sessions", tune, btune)):
        if doc:
            print(headline_row(label, doc, base))
    print()


def session_table(doc, base):
    keys = sorted(doc["sessions"], key=lambda k: -per_engine(doc, "dino")["headline"]["5"]["per_session"][k]["f1_mean"])
    print("| Session | Pictures | Plants | Index: F1 | count | | Index and rows: F1 | count | | DINOv2: F1 (mean, sd) | seeds that pass | count error, lowest to highest | ShuffleNetV2: F1 (mean, sd) | seeds that pass | count error, lowest to highest |")
    print("|---|--:|--:|--:|--:|---|--:|--:|---|--:|--:|--:|--:|--:|--:|")
    for k in keys:
        a, b = base["variants"]["index"]["per_session"][k], base["variants"]["index_and_rows"]["per_session"][k]
        cells = [f"`{k}`", str(doc["pictures"][k]), f"{doc['labelled'][k]:,}",
                 f"{a['f1']:.3f}", f"{a['count_error']:+.1%}", mark(a), f"{b['f1']:.3f}", f"{b['count_error']:+.1%}", mark(b)]
        for e in ENGINES:
            s = per_engine(doc, e)["headline"]["5"]["per_session"][k]
            cells += [f"{s['f1_mean']:.3f}, {s['f1_sd']:.3f}", f"{s['passed_seeds']} of {s['runs']}",
                      f"{s['count_error_min']:+.0%} to {s['count_error_max']:+.0%}"]
        print("| " + " | ".join(cells) + " |")
    print()


def pooled_pictures(doc, engine, k=5, skip_clicked=False):
    runs = [r for rs in per_engine(doc, engine)["runs"].values() for r in rs if r["k"] == k]
    return runs


def prose(label, doc, base):
    print(f"### Numbers for the text: {label}\n")
    for e in ENGINES:
        h = per_engine(doc, e)["headline"]["5"]
        ps = h["per_session"]
        ranked = sorted(ps.items(), key=lambda kv: -kv[1]["f1_mean"])
        n = len(ranked)
        top = ranked[: max(1, n // 2)]
        top_n = len(top)
        print(f"{NAMES[e]} ({e}), K = 5, {h['seeds']} seeds:")
        print(f"  sessions passing per seed: {h['passed_per_seed']}, mean {h['passed_mean']:.1f}, lowest {h['passed_min']}, highest {h['passed_max']} of {h['sessions']}")
        print(f"  sessions that pass on every seed: {h['sessions_passing_every_seed']} of {h['sessions']}")
        print(f"  F1 averaged over sessions: {h['f1_mean_over_sessions']:.3f}, sd over seeds {h['f1_sd_over_seeds']:.3f}")
        print(f"  the {top_n} best sessions by mean F1: F1 from {top[-1][1]['f1_mean']:.3f} to {top[0][1]['f1_mean']:.3f}; "
              f"mean absolute count error from {min(v['abs_count_error_mean'] for _, v in top):.1%} to {max(v['abs_count_error_mean'] for _, v in top):.1%}")
        print(f"  the worst session: {ranked[-1][0]} with F1 {ranked[-1][1]['f1_mean']:.3f}")
        runs = pooled_pictures(doc, e)
        full = np.mean([total(r).f1 for r in runs])
        less = np.mean([total(r, True).f1 for r in runs])
        print(f"  F1 over all runs scoring every picture: {full:.3f}; leaving out the clicked picture: {less:.3f}")
        cap = MAX_RUNG[per_engine(doc, e)["params"]["engine"]]
        share = np.mean([r["rung"] == cap for r in runs])
        print(f"  runs at the finest rung the engine may use: {share:.0%}")
        eng = per_engine(doc, e)["params"]["engine"]
        ratio = [STRIDES[eng] / rung_scale(r["rung"]) / doc["spacing_px"][k] for k, rs in per_engine(doc, e)["runs"].items()
                 for r in rs if r["k"] == 5]
        print(f"  cell side over label spacing actually used: median {np.median(ratio):.2f}, from {min(ratio):.2f} to {max(ratio):.2f}")
        sizes = [r["size_px"] for rs in per_engine(doc, e)["runs"].values() for r in rs if r["k"] == 5]
        print(f"  plant size estimated from the clicks: median {np.median(sizes):.0f} px, from {min(sizes):.0f} to {max(sizes):.0f}")
        print()
    # the index baselines on the same sessions
    for variant in ("index", "index_and_rows"):
        b = base["variants"][variant]["summary"]
        print(f"  baseline {variant}: {b['passed']} of {b['sessions']} pass; pooled F1 {b['pooled_f1']:.3f}")
    print()


def k_table(label, doc):
    ks = doc["ks"]
    print(f"{label}:\n")
    print("| K | DINOv2: F1 (mean over sessions, sd over seeds) | sessions that pass per seed (lowest to highest) | ShuffleNetV2: F1 | sessions that pass per seed |")
    print("|--:|--:|--:|--:|--:|")
    for k in ks:
        cells = [str(k)]
        for e in ENGINES:
            h = per_engine(doc, e)["headline"][str(k)]
            cells += [f"{h['f1_mean_over_sessions']:.3f}, {h['f1_sd_over_seeds']:.3f}", f"{h['passed_mean']:.1f} ({h['passed_min']} to {h['passed_max']})"]
        print("| " + " | ".join(cells) + " |")
    print()


def stride_table(stride):
    if not stride:
        return
    print("Cell side over plant spacing, tuning sessions, K = 5, seeds 0 to 9 (F1 mean over sessions, sessions that pass per seed):\n")
    print("| Cell side / spacing | DINOv2: F1 | passing | sessions where the cell is clamped to the finest allowed | ShuffleNetV2: F1 | passing |")
    print("|--:|--:|--:|--:|--:|--:|")
    sp = stride["spacing_px"]
    finest = {e: STRIDES[e] / rung_scale(MAX_RUNG[e]) for e in ("dino", "shuffle-s2", "shuffle-s3")}
    shuffle_engine = "shuffle"
    for i, rho in enumerate(stride["rho"]):
        d, s = stride["engines"]["dino"][i], stride["engines"][shuffle_engine][i]
        clamped = sum(1 for v in sp.values() if rho * v < finest["dino"])
        print(f"| {rho:.3f} | {d['f1']:.3f} | {d['passed_mean']:.1f} ({d['passed_min']} to {d['passed_max']}) | {clamped} of {len(sp)} | "
              f"{s['f1']:.3f} | {s['passed_mean']:.1f} ({s['passed_min']} to {s['passed_max']}) |")
    print()
    print(f"Median label spacing of the tuning sessions: {np.median(list(sp.values())):.0f} px, from {min(sp.values()):.0f} to {max(sp.values()):.0f}.\n")


def speed_table(speed):
    if not speed:
        return
    env = speed["environment"]
    print(f"Speed on {env['cpu']}, {speed['threads']} threads, {env['date']}, {env['os']}, Python {env['python']}, torch {env.get('torch')}.\n")
    print("| Engine | Features of one picture: seconds per megapixel (median, range) | Size pass: seconds | Fit: seconds | Score and peaks: seconds per megapixel | After the last click, features cached: seconds | One picture from clicks to result: seconds per megapixel |")
    print("|---|--:|--:|--:|--:|--:|--:|")
    for e in ENGINES:
        rows = speed["engines"][e]["rows"]
        f = np.array([r["features_other_s"] / r["megapixels_other"] for r in rows])
        sc = np.array([r["score_other_s"] / r["megapixels_other"] for r in rows])
        after = np.array([r["fit_s"] + r["score_other_s"] for r in rows])
        e2e = np.array([r["one_picture_end_to_end_s"] / r["megapixels_clicked"] for r in rows])
        print(f"| {NAMES[e]} | {np.median(f):.2f} ({f.min():.2f} to {f.max():.2f}) | {np.median([r['size_s'] for r in rows]):.2f} | "
              f"{np.median([r['fit_s'] for r in rows]):.2f} | {np.median(sc):.3f} | {np.median(after):.2f} | {np.median(e2e):.2f} ({e2e.min():.2f} to {e2e.max():.2f}) |")
    print()


def main():
    held, tune, stride, speed = load("held_out.json"), load("tune.json"), load("stride.json"), load("speed.json")
    bheld, btune = load("exg_held_out.json"), load("exg_tune.json")
    print("## The result in one table\n")
    summary_table(held, tune, bheld, btune)
    for label, doc, base in (("Held-out sessions", held, bheld), ("Tuning sessions", tune, btune)):
        if doc:
            print(f"## {label}, per session\n")
            session_table(doc, base)
            prose(label, doc, base)
            k_table(f"## Clicks curve, {label}", doc)
    stride_table(stride)
    speed_table(speed)
    if held:
        print("Extraction times written during the held-out run (uncached, one picture at a time):\n")
        for e in ENGINES:
            t = [x for x in held["extraction_timings"] if x["engine"] == per_engine(held, e)["params"]["engine"]]
            if t:
                v = np.array([x["seconds"] / x["megapixels"] for x in t])
                print(f"  {e}: {len(t)} extractions, median {np.median(v):.2f} s per megapixel, from {v.min():.2f} to {v.max():.2f}")
        print()
    if tune:
        for e in ENGINES:
            log = json.loads((R / f"tuning_{e}.json").read_text(encoding="utf-8"))
            ch = log["chosen"]
            print(f"Tuning, {e}: {len(log['log'])} settings evaluated, chosen mean F1 {ch['f1']:.4f}; settings {ch['params']}")


if __name__ == "__main__":
    main()
