"""C6 tables: planner query and roadmap build times, Python vs C++
(scripts/bench_core_plan.py), and the Q2 benchmark re-run on C++
(scripts/bench_plan.py --engine cpp --builder cpp) checked against the
recorded Python run.

    python scripts/summarize_core_c6.py --timing docs/runs/c6_plan_timing.jsonl \\
        --rerun docs/runs/c6_q2_cpp.jsonl.gz --recorded docs/runs/q2_results.jsonl.gz

Prints Markdown. Medians are over every query of every map; the spread is
the 25th-75th percentile and min-max.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ENGINES = ("python", "cpp")
# fields of a Q2 query row that must not depend on who planned it
TIMING_KEYS = {"plan_s", "metrics_s", "safe_smooth_s", "preserve_smooth_s", "started", "engine"}


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def family(name: str) -> str:
    if name.startswith("movingai"):
        return "MovingAI (50)"
    if name.startswith("houseexpo"):
        return "HouseExpo (20)"
    return "synthetic (24)"


def planner_group(tag: str) -> str:
    return "weighted_astar (9 λ)" if tag.startswith("weighted_astar") else tag


def ms(x: float) -> str:
    return f"{x * 1e3:.3f}" if x < 0.01 else f"{x * 1e3:.2f}" if x < 1 else f"{x * 1e3:.1f}"


def spread(v: np.ndarray) -> str:
    p25, p75 = np.percentile(v, [25, 75])
    return f"{ms(p25)}–{ms(p75)} ({ms(v.min())}–{ms(v.max())})"


def timing_tables(path: Path) -> None:
    rows = read_jsonl(path)
    header = next(r for r in rows if r["row"] == "header")
    footer = next((r for r in rows if r["row"] == "footer"), None)
    maps = [r for r in rows if r["row"] == "map"]
    m = header["machine"]
    print(f"Timing run {header['started']}: {len(maps)} maps, power {header['power']}"
          f"{' -> ' + footer['power'] if footer else ''}, {m['cpu']}, {m['platform']}, "
          f"Python {m['python']}, NumPy {m['numpy']}, Numba {m['numba']}, "
          f"{header['compiler']}, commit {header['commit']} (core diff {header['core_diff_sha1']})"
          + (f", wall {footer['wall_s']:.0f} s" if footer else ""))
    disagree = sum(r["disagree"] for r in maps)
    print(f"Python/C++ disagreements while timing (success or expansions): {disagree}\n")

    per_tag: dict[str, dict[str, list[float]]] = defaultdict(lambda: {e: [] for e in ENGINES})
    for r in maps:
        for tag, d in r["plan_s"].items():
            for e in ENGINES:
                per_tag[planner_group(tag)][e].extend(d[e])
                if tag.startswith("weighted_astar"):
                    per_tag[tag][e].extend(d[e])
    print("| Planner | Runs | Python median, ms | Python IQR (min–max) | C++ median, ms "
          "| C++ IQR (min–max) | Speedup (medians) | Speedup (totals) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    order = sorted(per_tag, key=lambda t: (t.startswith("weighted_astar@"), t))
    for tag in order:
        py, cpp = (np.array(per_tag[tag][e]) for e in ENGINES)
        print(f"| {tag} | {len(py)} | {ms(np.median(py))} | {spread(py)} | {ms(np.median(cpp))} | "
              f"{spread(cpp)} | **{np.median(py) / np.median(cpp):.2f}×** | "
              f"{py.sum() / cpp.sum():.2f}× |")

    print("\nBuild plus every query, summed (seconds):\n")
    print("| Maps | Python build | C++ build | Python queries | C++ queries "
          "| Python total | C++ total | Speedup |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in maps:
        groups[family(r["map"])].append(r)
        groups["all (94)" if len(maps) == 94 else f"all ({len(maps)})"].append(r)
    for name, rs in groups.items():
        b = {e: sum(r["build_s"][e] for r in rs) for e in ENGINES}
        q = {e: sum(sum(d[e]) for r in rs for d in r["plan_s"].values()) for e in ENGINES}
        t = {e: b[e] + q[e] for e in ENGINES}
        print(f"| {name} | {b['python']:.2f} | {b['cpp']:.2f} | {q['python']:.2f} | {q['cpp']:.2f} "
              f"| {t['python']:.2f} | {t['cpp']:.2f} | **{t['python'] / t['cpp']:.2f}×** |")
    by_size: dict[int, list[dict]] = defaultdict(list)
    for r in maps:
        if r["source"] == "random_obstacles":
            by_size[r["height"]].append(r)
    if by_size:
        print("\nrandom_obstacles by size (5 seeds each; build and queries per map, median ms):\n")
        print("| Size | Python build | C++ build | Python queries/map | C++ queries/map | Speedup |")
        print("| --- | --- | --- | --- | --- | --- |")
        for size, rs in sorted(by_size.items()):
            b = {e: np.median([r["build_s"][e] for r in rs]) for e in ENGINES}
            q = {e: np.median([sum(sum(d[e]) for d in r["plan_s"].values()) for r in rs])
                 for e in ENGINES}
            print(f"| {size}² | {ms(b['python'])} | {ms(b['cpp'])} | {ms(q['python'])} | "
                  f"{ms(q['cpp'])} | {(b['python'] + q['python']) / (b['cpp'] + q['cpp']):.2f}× |")


def key(r: dict) -> tuple:
    return (r["map"], r["query"], r["planner"], r["lam"], r["variant"])


def rerun_tables(rerun_path: Path, recorded_path: Path) -> None:
    rerun = read_jsonl(rerun_path)
    recorded = read_jsonl(recorded_path)
    new_q = {key(r): r for r in rerun if r["row"] == "query"}
    old_q = {key(r): r for r in recorded if r["row"] == "query" and r["planner"] != "rrt_star"}
    missing = sorted(set(old_q) - set(new_q))
    extra = sorted(set(new_q) - set(old_q))
    print(f"\nQ2 re-run on C++ vs recorded {recorded_path.name}: {len(new_q)} rows re-run, "
          f"{len(old_q)} recorded non-RRT rows, {len(missing)} missing, {len(extra)} extra")
    fields = sorted({k for r in old_q.values() for k in r} - TIMING_KEYS - {"row"})
    same = defaultdict(int)
    differ: dict[str, list] = defaultdict(list)
    for k, old in old_q.items():
        new = new_q.get(k)
        if new is None:
            continue
        for f in fields:
            a, b = old.get(f), new.get(f)
            equal = a == b or (isinstance(a, float) and isinstance(b, float)
                               and math.isnan(a) and math.isnan(b))
            if equal:
                same[f] += 1
            else:
                differ[f].append((k, a, b))
    n = len(set(old_q) & set(new_q))
    for f in ("success", "length_px", "expansions", "min_clearance_px", "mean_clearance_px",
              "collision_free", "safe_length_px", "preserve_length_px"):
        print(f"  {f}: {same[f]}/{n} identical")
    bad = {f: v for f, v in differ.items()}
    print(f"  fields compared: {len(fields)}; fields with any difference: {sorted(bad) or 'none'}")
    for f, v in sorted(bad.items()):
        print(f"    {f}: {len(v)} rows, e.g. {v[:3]}")

    # where the time of a Q2 run goes now
    maps = [r for r in rerun if r["row"] == "map"]
    build = sum(r["build_s"] for r in maps)
    plan = sum(r["plan_s"] for r in new_q.values())
    metrics = sum(r["metrics_s"] for r in new_q.values())
    rrt = sum(r["plan_s"] for r in recorded if r["row"] == "query" and r["planner"] == "rrt_star")
    rec_plan = sum(r["plan_s"] for r in old_q.values())
    rec_build = sum(r["build_s"] for r in recorded if r["row"] == "map")
    print("\n| Part of a Q2 run | Who | Seconds |")
    print("| --- | --- | --- |")
    print(f"| roadmap builds (94) | C++ | {build:.1f} |")
    print(f"| grid-planner queries ({len(new_q)}) | C++ | {plan:.1f} |")
    print(f"| path metrics and smoothing of those rows | Python | {metrics:.1f} |")
    print(f"| RRT* (820 queries, recorded run, not re-run) | Python | {rrt:.1f} |")
    print(f"\nRecorded Python run, same parts: builds {rec_build:.1f} s, grid-planner queries "
          f"{rec_plan:.1f} s (another session, so only a rough comparison).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", type=Path)
    ap.add_argument("--rerun", type=Path)
    ap.add_argument("--recorded", type=Path, default=Path("docs/runs/q2_results.jsonl.gz"))
    args = ap.parse_args()
    if args.timing:
        timing_tables(args.timing)
    if args.rerun:
        rerun_tables(args.rerun, args.recorded)


if __name__ == "__main__":
    main()
