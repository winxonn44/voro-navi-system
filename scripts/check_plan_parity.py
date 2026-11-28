"""C6 parity: the C++ planners against the Python ones on every non-RRT query
of a Q2 config, end to end.

For each map the Python pipeline (roadmap.py + Numba planners) and the C++
pipeline (build_roadmap(builder="cpp") + engine="cpp") run on the same seeded
queries as scripts/bench_plan.py. Every planner run is compared on success,
path (pixel for pixel), path length, expansions and info (fail reason,
entry/exit pixels, weighted cost), all exactly. One JSON line per map with the
counts, one per mismatch, and a final summary line with machine info.

    python scripts/check_plan_parity.py --config configs/bench_q2_quick.yaml
    python scripts/check_plan_parity.py --config configs/bench_q2.yaml --out docs/runs/c6_parity.jsonl

Not a timing run: plan_s is ignored. tests/test_cpp_planner_parity.py runs
the quick config through `compare_map` on CI.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from bench_jfa import machine_info
from bench_plan import sample_queries
from voronav.config import Q2Config, load_q2_config
from voronav.map_sources import expand_all
from voronav.planning import astar_plan, build_roadmap, voronoi_plan, weighted_astar_plan

ROADMAP_FIELDS = ("nearest", "clearance", "safe", "skeleton", "bridges")
ROADMAP_STATS = ("n_pruned", "n_bridges", "bridge_px")


def path_length(path: np.ndarray | None) -> float:
    if path is None:
        return math.inf
    return float(np.hypot(*np.diff(path, axis=0).T).sum())


def build(cfg: Q2Config, occ: np.ndarray, builder: str):
    r = cfg.roadmap
    return build_roadmap(occ, robot_radius=cfg.q2.robot_radius, min_angle_deg=r.min_angle_deg,
                         raster_slack_px=r.raster_slack_px, min_piece_px=r.min_piece_px,
                         bridge_lam=r.bridge_lam, backend=r.backend, variant=r.variant,
                         builder=builder)


def planner_runs(cfg: Q2Config, rm, start, goal):
    """(tag, run(engine) -> PlanResult) for every non-RRT planner of the config."""
    q2 = cfg.q2
    for planner in q2.planners:
        if planner == "voronoi":
            for v in q2.voronoi_variants:
                yield f"voronoi[{v.name}]", lambda e, v=v: voronoi_plan(
                    rm, start, goal, join=v.join, join_lam=v.join_lam,
                    roadmap_lam=v.roadmap_lam, engine=e)
        elif planner == "astar":
            yield "astar", lambda e: astar_plan(rm.safe, start, goal, engine=e)
        elif planner == "weighted_astar":
            for lam in q2.lambdas:
                yield f"weighted_astar@{lam:g}", lambda e, lam=lam: weighted_astar_plan(
                    rm.safe, rm.clearance, start, goal, lam, engine=e)


def differences(py, cpp) -> list[str]:
    """Which fields of two PlanResults differ (plan_s excluded)."""
    out = []
    if py.planner != cpp.planner:
        out.append("planner")
    if py.success != cpp.success:
        out.append("success")
    if py.path is not None and cpp.path is not None:
        if py.path.dtype != cpp.path.dtype or py.path.shape != cpp.path.shape:
            out.append("path_shape")
        elif not np.array_equal(py.path, cpp.path):
            out.append("path")
    if path_length(py.path) != path_length(cpp.path):
        out.append("length")
    if py.expansions != cpp.expansions:
        out.append("expansions")
    if py.info != cpp.info:
        out.append("info")
    return out


@dataclass
class Tally:
    runs: int = 0
    success_py: int = 0
    success_cpp: int = 0
    same_success: int = 0
    same_path: int = 0
    same_length: int = 0
    same_expansions: int = 0
    same_info: int = 0
    by_planner: dict = field(default_factory=dict)

    def add(self, tag: str, py, cpp, diff: list[str]) -> None:
        self.runs += 1
        self.success_py += py.success
        self.success_cpp += cpp.success
        self.same_success += "success" not in diff
        self.same_path += not ({"path", "path_shape", "success"} & set(diff))
        self.same_length += "length" not in diff
        self.same_expansions += "expansions" not in diff
        self.same_info += "info" not in diff
        key = tag.split("@")[0]
        n, bad = self.by_planner.get(key, (0, 0))
        self.by_planner[key] = (n + 1, bad + bool(diff))

    def merge(self, other: Tally) -> None:
        for k in ("runs", "success_py", "success_cpp", "same_success", "same_path",
                  "same_length", "same_expansions", "same_info"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        for key, (n, bad) in other.by_planner.items():
            n0, bad0 = self.by_planner.get(key, (0, 0))
            self.by_planner[key] = (n0 + n, bad0 + bad)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("runs", "success_py", "success_cpp", "same_success",
                                              "same_path", "same_length", "same_expansions",
                                              "same_info")} | {
            "by_planner": {k: {"runs": n, "mismatched": bad}
                           for k, (n, bad) in sorted(self.by_planner.items())}}


def compare_map(cfg: Q2Config, map_i: int, m) -> tuple[Tally, list[dict], dict]:
    """Both pipelines on one map's queries: (tally, mismatch rows, map info)."""
    q2 = cfg.q2
    h, w = m.occ.shape
    rm_py = build(cfg, m.occ, "python")
    rm_cpp = build(cfg, m.occ, "cpp")
    roadmap_diff = [k for k in ROADMAP_FIELDS
                    if not np.array_equal(getattr(rm_py, k), getattr(rm_cpp, k))]
    roadmap_diff += [k for k in ROADMAP_STATS if getattr(rm_py, k) != getattr(rm_cpp, k)]
    rng = np.random.default_rng([q2.seed, map_i])  # bench_plan.py's query stream
    queries = sample_queries(rm_py.safe, q2.queries_per_map, q2.min_dist_frac * math.hypot(h, w),
                             rng)
    tally, bad = Tally(), []
    for qi, (start, goal) in enumerate(queries):
        py_runs = dict(planner_runs(cfg, rm_py, start, goal))
        cpp_runs = dict(planner_runs(cfg, rm_cpp, start, goal))
        for tag, run in py_runs.items():
            py, cpp = run("python"), cpp_runs[tag]("cpp")
            diff = differences(py, cpp)
            tally.add(tag, py, cpp, diff)
            if diff:
                bad.append({
                    "row": "mismatch", "map": m.name, "query": qi, "start": list(start),
                    "goal": list(goal), "planner": tag, "fields": diff,
                    "success": [py.success, cpp.success],
                    "length_px": [path_length(py.path), path_length(cpp.path)],
                    "expansions": [py.expansions, cpp.expansions],
                    "info": [py.info, cpp.info],
                })
    info = {"map": m.name, "height": h, "width": w, "n_queries": len(queries),
            "roadmap_identical": not roadmap_diff, "roadmap_diff": roadmap_diff}
    return tally, bad, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="JSONL to write (default: print only)")
    args = ap.parse_args()
    cfg = load_q2_config(args.config)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    total, maps, n_bad = Tally(), 0, 0
    out = open(args.out, "w") if args.out else None
    try:
        for map_i, m in enumerate(expand_all(cfg.q2.maps)):
            tally, bad, info = compare_map(cfg, map_i, m)
            total.merge(tally)
            maps += 1
            n_bad += len(bad)
            print(f"{m.name:28s} runs={tally.runs:4d} mismatches={len(bad)}"
                  + ("" if info["roadmap_identical"] else f"  ROADMAP DIFFERS {info['roadmap_diff']}"))
            for row in bad[:5]:
                print("   ", json.dumps(row), file=sys.stderr)
            if out:
                out.write(json.dumps({"row": "map", "started": started, **info,
                                      **tally.as_dict()}) + "\n")
                for row in bad:
                    out.write(json.dumps(row) + "\n")
                out.flush()
        summary = {"row": "summary", "started": started, "config": str(args.config),
                   "maps": maps, "mismatches": n_bad, **total.as_dict(),
                   "machine": machine_info()}
        if out:
            out.write(json.dumps(summary) + "\n")
    finally:
        if out:
            out.close()
    print(json.dumps({k: v for k, v in summary.items() if k != "machine"}, indent=1))
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
