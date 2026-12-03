# Q2 results: Voronoi roadmap vs A*, weighted A* and RRT*

Summary and context: the [README](../README.md).

`configs/bench_q2.yaml` as committed: **94 maps** (20 random-obstacle maps at
128²–1024², a corridor, 3 two-room maps, 50 MovingAI maps in 5 sets, 20
HouseExpo houses), up to 50 seeded start/goal pairs per map, robot radius 2 px.
Every planner ran the same **4,100 queries**: 58,220 planner runs in 17
minutes on the M4 MacBook Air. Roadmap bridges are clearance-weighted
(`bridge_lam: 64`); see "Study history" below for the earlier run. All successful paths from every planner passed
the independent collision check (exact EDT), with **zero failures**. Grid A*,
weighted A* and every Voronoi variant solved 4,100 of 4,100; RRT* (3,000
iterations, every 5th query) solved 656 of 820. Raw data:
`docs/runs/q2_results.jsonl.gz` (`gunzip -k` to use); all tables: [`docs/q2/q2_summary.md`](q2/q2_summary.md).

![Clearance vs detour](q2/q2_tradeoff.png)

| planner (raw paths) | length / A* (median) | mean clearance | min clearance | median query |
| --- | --- | --- | --- | --- |
| Grid A* | 1.00 | 16.6 px | 2.93 px | 1.12 ms |
| Weighted A*, λ = 16 | 1.07 | 24.6 px | 6.98 px | 4.36 ms |
| Weighted A*, λ = 64 | 1.11 | 26.5 px | 7.29 px | 5.28 ms |
| **Voronoi, `nearest`** (original) | 1.25 | 28.3 px | 6.80 px | **0.78 ms** |
| Voronoi, `nearest-road16` | 1.26 | 29.0 px | 7.12 px | 1.02 ms |
| **Voronoi, `best64`** (joint join, weighted roadmap) | 1.18 | 28.4 px | 7.24 px | 3.96 ms |
| RRT* (pure Python, 656 solved) | 0.96 | 20.8 px | 3.31 px | 184 ms |

**Against grid A\*, the claim holds.** On the same queries, the original
Voronoi planner's minimum clearance was at least A*'s in **99.5%** of queries,
mean clearance was 11.7 px higher (+70%), and paths were 25% longer. Queries
were 1.5× faster once the roadmap was built. The build pays for itself after
about 46 queries per map:

![Amortized time](q2/q2_amortized.png)

**Against a tuned clearance-weighted A\*, clearance is a tie, and speed is
the difference.** Weighted A* traces a smooth curve of length against
clearance, and the Voronoi variants sit at its high-clearance end. Paired by
query, `best64` against λ = 64:

- minimum clearance equal or higher in **96.5%** of queries (median difference
  exactly 0), mean clearance +1.8 px, paths 5.8% longer, queries 1.5× faster;
- the speedup grows with map size (2.4–2.7× on random 512²–1024²) and
  *reverses* on small maps (0.7× on HouseExpo houses, which average 311 px),
  where the three-layer joint join costs more than it saves;
- `nearest-road16` against λ = 16 trades the other way: 3.6× faster and
  +4.4 px mean clearance, but 16.4% longer.

So the honest headline is: **Voronoi roadmaps match the safety of a tuned
weighted A\*, and are faster per query on large maps once built.** It is not
that they are uniquely safe.

**Where Voronoi loses:**

1. **Rare but large minimum-clearance losses.** In 43 of 4,100 queries
   (72 with shortest-path bridges), `best64`'s narrowest point was more than
   2 px tighter than weighted A*'s (worst 16 px), concentrated on street maps.
   That's why its *average* minimum (7.24 px) still trails λ = 64 (7.29 px)
   despite the 96.5% tie-or-win rate. The causes were diagnosed on the
   original 72 ([Q2_HARNESS.md](Q2_HARNESS.md)): the open map edge (29), shortest-path
   bridges (23, now fixed), the λ cost setting (17) and skeleton gaps (3).
   The map edge remains: the roadmap treats the edge of an unwalled map as
   open space, so it doesn't steer away from it.
2. **Narrow-passage maps** (supplement, below): 1.8–2.4× longer paths on room
   maps for about 1 px more clearance.
3. **Fragmented skeletons need many bridges:** Baldur's Gate maps average 62
   per map and room maps 865. Since the repair became a single pass, builds
   stay at a median of 10–260 ms per map family (the 1024² maps are slowest).

**Smoothing** (applied identically to every planner, never lowering the
minimum clearance) closes most of the length gap. Smoothed `best64` is 1.13×
A* length against 1.10× for smoothed λ = 64 weighted A*, with clearances
unchanged.

## Supplement: narrow-passage maps (robot radius 1 px)

At radius 2 px, all 10 MovingAI *room* maps and 2 of the *maze* maps
produced **no queries**: their 1–2 px doors and corridors are closed to a
radius-2 robot, so no start/goal pair lies in one reachable region. The
harness logged this, but the first summary silently dropped those maps, so
they are reported here as a separate condition (`configs/bench_q2_narrow.yaml`;
20 maps, 1,000 queries, 14,200 runs, zero collisions; raw data
`docs/runs/q2_narrow_results.jsonl.gz`;
[`docs/q2/q2_narrow_summary.md`](q2/q2_narrow_summary.md)):

| set | Voronoi `nearest` vs A*: length | mean clearance gain | `best64` vs λ = 64 weighted A*: length | speedup |
| --- | --- | --- | --- | --- |
| maze (10) | 1.24× | +3.6 px | 1.02× | 1.9× |
| room (10) | **2.10×** | +3.2 px | **1.92×** | 4.2× |

Room maps are Voronoi's worst case. Every 1 px door limits all planners to
the same minimum clearance, so the skeleton's detours through room centers
buy almost nothing. Clearance-weighted bridges make this slightly worse than
shortest ones (2.02× in the first run). The skeleton is extremely fragmented
(the 8-room maps need about 2,950 bridges), which originally took 25 s to
repair with one search per bridge; the single-pass repair builds every room
map in 79–117 ms. RRT* solved 1 of 200 queries in these maps, the known
failure of sampling planners in narrow passages.

## Study history

The study was run twice, and both versions are in git history.

- **v1** (commit `c06bd4e`): shortest-path bridges. 72 large clearance
  losses to weighted A*, a 95.0% tie-or-win rate, and up to 25 s builds on
  room maps.
- **v2** (this section): after diagnosing those losses, bridges are
  clearance-weighted and the repair runs as a single pass. Large losses fell
  to 43, the tie-or-win rate rose to 96.5%, the original planner's minimum
  clearance rose from 6.60 to 6.80 px, and builds got 2–300× faster. Same
  maps, queries and seeds; only the roadmap changed.

## Caught by a fail-loud check

The first full run crashed on MovingAI `dao/lak303d` with "skeleton piece
unreachable inside its own region", an assertion in the roadmap repair. Free
regions had been labeled with 8-connectivity, but searches may not cut
corners, so two areas touching only at a corner are not mutually reachable:
that map has 4 regions under 8-connectivity but 24 reachable ones. Regions
and skeleton pieces are now labeled by `reachable_components`, using the
search's exact move rule, and a regression test covers the diagonal pinch.
The query sampler had the same mismatch and was fixed too. The run was
restarted from scratch, so no reported number mixes old and new code.


## How the roadmap and planners work

![Planners on example maps](q2/q2_example.png)

- **Roadmap:** obstacle boundary pixels → JFA (`jfa+2`, exact in every Q1
  instance) → generalized Voronoi diagram (GVD) pixels → one connected skeleton
  per free region. It takes 3–20 ms at 256² on the M4.
- **Planners:** the Voronoi planner joins the skeleton at the nearest skeleton
  pixel, follows it with A*, and leaves it at the goal. Grid A* and
  multi-source Dijkstra are compiled with Numba and share one search routine.
  RRT* is a pure-Python baseline, so only its path quality is comparable, not
  its timing.
- **Metrics** use SciPy's exact distance transform, independent of the
  JFA field the roadmap was built on, so the planner doesn't grade its own work.
- **First look:** on 15 random queries over 4 maps (robot radius 2 px),
  Voronoi paths averaged 21.6 px mean clearance against 13.9 for A*, and were
  about 24% longer. The full comparison is above.

Three design problems were caught while building this, and all are kept as tests:

1. **The angle rule broke real roadmap edges.** The first test for a GVD edge
   was angle-only: the two nearest sites must subtend at least 60°. It removed
   real boundaries where two different obstacles lie in similar directions
   from a pixel, splitting one free region's roadmap into about 120 pieces.
   Now sites on *different* obstacles always form an edge, and the angle rule
   (with a 2 px tolerance for pixel staircases on curves) applies only within
   one obstacle. Obstacles are labeled with the outer 1 px frame removed, so a
   border wall doesn't merge everything that touches it.
2. **Pruning to the largest piece deleted a door.** Keeping only the largest
   skeleton piece per region cut the line through a door between two rooms.
   Pieces are now joined by the shortest safe path between them, and only
   fragments under 8 px are dropped. `n_bridges`, `bridge_px` and `n_pruned`
   are recorded for every map.
3. **RRT\* collision check too coarse.** RRT* checked segments every 0.5 px
   while the independent metric checked every 0.25 px, and the metric caught
   corner pixels the planner had skipped. Both now use 0.25 px.

**Known limitation:** joining the skeleton at the *nearest* pixel can make a
short detour into a corner spur (visible at the start of the two-rooms path).
A dedicated shortcut for the entry and exit segments has not been tried;
the line-of-sight smoothing every planner gets (above) is the only
post-processing.
