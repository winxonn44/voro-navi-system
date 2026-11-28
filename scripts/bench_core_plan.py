"""C6 timing: the Q2 benchmark's roadmap builds and grid-planner queries,
Python (Numba) against the C++ core, on the same maps and queries.

For every map of the config: the roadmap is built by both builders (Python
first), then every query runs every non-RRT planner on both engines,
interleaved (Python first on even queries, C++ first on odd ones, so slow
drift from heat or background load hits both alike). Each engine plans on its
own builder's roadmap, which C5 showed identical. Results are checked to
agree (success and expansions) as they are timed. RRT*, path metrics and
smoothing are not run: see scripts/bench_plan.py for the whole harness.

    python scripts/bench_core_plan.py --config configs/bench_q2.yaml --out docs/runs/c6_plan_timing.jsonl

Refuses to run on battery. One header row (machine, power, git state), then
one row per map with the build times and every query's plan_s per planner and
engine (lists in query order). scripts/summarize_core_c6.py makes the tables.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

import numpy as np

from bench_core_roadmap import git_state, power_state, require_ac, sh
from bench_jfa import machine_info
from bench_plan import sample_queries
from check_plan_parity import build, planner_runs
from voronav.config import load_q2_config
from voronav.map_sources import expand_all, two_rooms


def warmup(cfg) -> None:
    """JIT-compile the Numba kernels and touch the C++ code paths."""
    occ = two_rooms(60, 100)
    for builder, engine in (("python", "python"), ("cpp", "cpp")):
        rm = build(cfg, occ, builder)
        for _, run in planner_runs(cfg, rm, (10, 10), (50, 90)):
            run(engine)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bench_q2.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", type=int, help="only the first N maps (smoke runs)")
    args = ap.parse_args()

    power = require_ac()
    cfg = load_q2_config(args.config)
    q2 = cfg.q2
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t_run = time.perf_counter()
    warmup(cfg)
    with open(args.out, "w") as f:
        f.write(json.dumps({
            "row": "header", "started": started, "config": args.config, "power": power,
            "machine": machine_info(), "compiler": sh("c++", "--version").splitlines()[0],
            **git_state(),
            "note": "plan_s per query, Python and C++ interleaved; RRT*, metrics, smoothing not run",
        }) + "\n")
        for map_i, m in enumerate(expand_all(q2.maps)):
            if args.maps is not None and map_i >= args.maps:
                break
            h, w = m.occ.shape
            rm = {}
            build_s = {}
            for builder in ("python", "cpp"):
                rm[builder] = build(cfg, m.occ, builder)
                build_s[builder] = rm[builder].build_s
            rng = np.random.default_rng([q2.seed, map_i])  # bench_plan.py's query stream
            queries = sample_queries(rm["python"].safe, q2.queries_per_map,
                                     q2.min_dist_frac * math.hypot(h, w), rng)
            plan_s: dict[str, dict[str, list[float]]] = {}
            disagree = 0
            for qi, (start, goal) in enumerate(queries):
                runs = {e: dict(planner_runs(cfg, rm[e], start, goal)) for e in ("python", "cpp")}
                order = ("python", "cpp") if qi % 2 == 0 else ("cpp", "python")
                for tag in runs["python"]:
                    res = {e: runs[e][tag](e) for e in order}
                    for e in order:
                        plan_s.setdefault(tag, {"python": [], "cpp": []})[e].append(res[e].plan_s)
                    py, cpp = res["python"], res["cpp"]
                    disagree += (py.success != cpp.success) or (py.expansions != cpp.expansions)
            f.write(json.dumps({
                "row": "map", "map": m.name, "source": m.source, "height": h, "width": w,
                "n_queries": len(queries), "build_s": build_s, "plan_s": plan_s,
                "disagree": disagree, "power": power_state(),
            }) + "\n")
            f.flush()
            tot = {e: build_s[e] + sum(sum(v[e]) for v in plan_s.values()) for e in ("python", "cpp")}
            print(f"{m.name:28s} {h}x{w} python {tot['python']:7.3f} s  cpp {tot['cpp']:7.3f} s  "
                  f"x{tot['python'] / tot['cpp']:.2f}" + (f"  DISAGREE {disagree}" if disagree else ""))
            if q2.cooldown_s:
                time.sleep(q2.cooldown_s)
        f.write(json.dumps({"row": "footer", "wall_s": time.perf_counter() - t_run,
                            "power": power_state()}) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
