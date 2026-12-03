# voronav

[![core CI](https://github.com/winxonn44/voro-navi-system/actions/workflows/core.yml/badge.svg)](https://github.com/winxonn44/voro-navi-system/actions/workflows/core.yml)

From-scratch parallel Voronoi roadmaps for **offline, segmentation-driven
navigation**: SAM 2 free-space masks → generalized Voronoi diagram →
maximum-clearance paths, running entirely offline on a laptop.

The Voronoi engine is my own Jump Flooding Algorithm (JFA), built without a
geometry library, in four backends: a readable NumPy reference, a
multithreaded Numba kernel, a fused Metal kernel through PyTorch, and a
**C++20 core** (pybind11, a hand-written thread pool, sanitizers in CI) that
also runs the roadmap and the planners. Every backend is checked bit for bit
against the reference, and the reference against a brute-force oracle.

![Offline demo: SAM 2 floor mask, bird's-eye grid, Voronoi roadmap and paths](docs/q4/demo.gif)

*First-person video (TartanGround) → SAM 2 floor mask → bird's-eye grid →
Voronoi roadmap → path, about 0.5 s per frame on an M4 MacBook Air. Blue: the Voronoi path; orange: the grid A* path.*

## Results at a glance

| | Result | Details |
| --- | --- | --- |
| **Safety vs grid A\*** (94 maps, 4,100 queries) | minimum clearance at least A*'s in **99.5%** of queries, +70% mean clearance, 25% longer paths | [Q2](#q2-voronoi-roadmap-vs-a-weighted-a-and-rrt) |
| **On real SAM 2 masks** of first-person video | **≤ 0.1%** of plans collide for the clearance planners, against 0.6–1.1% for grid A* | [Q4](#q4-real-sam-2-on-first-person-video) |
| **Segmentation errors** | clearance roughly halves collisions from wall errors; a temporal vote cuts them from 14% to 4% at 20% bad frames | [Q3](#q3-what-segmentation-errors-do-to-path-safety) |
| **GPU** (fused Metal kernel) | **276×** faster than NumPy at 2048² (4.1 s → 15 ms), output bit-identical | [Q1](#q1-jfa-across-backends-threads-and-grid-sizes) |
| **C++20 core** | **3.4×** faster than 10-thread Numba at 2048², output bit-identical | [C++ core](#c-core-voronav-core-checkpoints-c4c6) |
| **C++ planners** | the same path, pixel for pixel, on all **57,400** benchmark planner runs; 1.33× end to end | [C++ core](#c-core-voronav-core-checkpoints-c4c6) |
| **Where it loses** | ties a tuned weighted A* on clearance (it wins on query speed); 2.1× longer paths through 1 px doors | [Q2](#q2-voronoi-roadmap-vs-a-weighted-a-and-rrt) |

**Companion repo:** [nav-ekf](https://github.com/winxonn44/nav-ekf), a
15-state error-state Kalman filter (IMU + position fixes) in Python and
C++20/Eigen, statistically consistent in simulation and evaluated on EuRoC.
Its poses will replace the ground-truth poses VoroNav's map alignment uses
today.

## Claim

The project is designed to support one measurable claim:

> A maximum-clearance roadmap built by a from-scratch parallel Voronoi engine
> on top of SAM segmentation produces safer paths than grid A* at comparable
> or faster planning time, and runs fully autonomously offline.

**Verdict after Q1–Q4:** supported, with caveats. On real SAM 2 masks of
first-person video, the Voronoi planner (`best64`) collided on ≤ 0.1% of
plans against 0.6–1.1% for grid A* (Q4). Against a tuned clearance-weighted
A*, its safety is a tie, and its advantage is query speed on large maps
(Q2). Segmentation, not planning, sets the frame rate: about 1.9 fps
end to end, of which the whole Voronoi side is about 4 ms (Q4). The video is
synthetic, so read Q4 as an upper bound on real-world accuracy.

## Research questions

Each question has a short summary below and a full write-up in `docs/`,
with the raw data, every table and the things that did not work.

| # | Question | Answer | Full write-up |
| --- | --- | --- | --- |
| Q1 | How does parallel JFA scale across backends, threads and grid size, and how much error does each variant leave? | GPU and scheduling bottlenecks measured and fixed; `jfa+2` exact in practice, not in general | [docs/Q1_RESULTS.md](docs/Q1_RESULTS.md) |
| Q2 | Voronoi roadmap vs grid A* vs RRT*: clearance, length, time, success | safer than A* in 99.5% of queries; ties tuned weighted A* on clearance, wins on query speed | [docs/Q2_RESULTS.md](docs/Q2_RESULTS.md) |
| Q3 | How does segmentation error carry through to path safety? | clearance roughly halves collisions from wall errors, does nothing for missed clutter; a temporal vote fixes isolated bad frames | [docs/Q3_RESULTS.md](docs/Q3_RESULTS.md) |
| Q4 | SAM variants on-device: latency vs mask quality vs path quality | SAM 2 masks fail safe; clearance planners ≤ 0.1% collisions; ~1.9 fps, segmentation-bound | [docs/Q4_RESULTS.md](docs/Q4_RESULTS.md) |

## Q1: JFA across backends, threads and grid sizes

720 configurations on the M4 (4 sizes × 3 densities × 4 variants × 15
backend settings), median of 5 runs. Raw data: `docs/runs/q1_results.jsonl`.

![JFA time per diagram](docs/q1/q1_throughput.png)

| `jfa+1`, 2048², 0.001 sites/px | time | vs NumPy |
| --- | --- | --- |
| NumPy reference | 4144 ms | 1× |
| PyTorch CPU (eager int64) | 3140 ms | 1.3× |
| Numba, 1 thread | 330 ms | 13× |
| Numba, 10 threads, dynamic rows | 72 ms | 58× |
| **PyTorch MPS (fused Metal kernel)** | **15 ms** | **276×** |

- **The GPU was slow because of unfused ops and emulated 64-bit division,
  not allocation.** Eager PyTorch ran about 141 full-grid kernels per pass,
  and the Apple GPU emulates int64 division. One fused Metal kernel with
  int32 math took the 2048² run from 1441 ms to 14 ms. Both hypotheses were tested
  one at a time.
- **Numba's dip at 6 threads was static row splitting** across 4
  performance and 6 efficiency cores. An atomic row counter made scaling
  monotonic: 4.6× at 10 threads.
- **Error:** plain JFA gets the distance wrong at up to 1.6e-4 of pixels.
  `jfa+2` was exact on every Q1 instance but is not exact in general (about
  9e-6 of pixels on many small random grids).

## C++ core (voronav-core, checkpoints C4–C6)

`core/` is a C++20 port of the JFA engine (pybind11, GoogleTest, Google
Benchmark; CI on macOS and Linux with ASan/UBSan and TSan), selected with
`backend="cpp"`. Its output is **bit-identical to the NumPy reference**:
`np.array_equal` on the site indices for every shape, density, variant,
thread count, schedule and kernel tested. The pinned 12 × 13 grid where
`jfa+2` is wrong comes out identically wrong in every backend.

Measured in one session on the M4 MacBook Air (on AC power, median of 20
runs; `jfa+1`, 0.1% sites, all passes):

| Grid | NumPy | Numba, 10 threads | **C++, 10 threads** | PyTorch MPS (GPU) |
| --- | --- | --- | --- | --- |
| 1024² | 783 ms | 15.4 ms | **5.1 ms** | 5.0 ms |
| 2048² | 3,931 ms | 64.2 ms | **19.1 ms** | 14.3 ms |
| 4096² | – | 281.9 ms | **81.7 ms** | 60.3 ms |

On this machine the C++ core is **3.4× faster than multithreaded Numba** at
2048² (2.8–3.7× across 1024²–4096², both `jfa+1` and `jfa+2`, 0.1% and 1%
sites). It is 17× faster than the first serial C++ port, mostly from a
division-free int16 (y, x) layout that Clang vectorizes and a lock-free
dynamic row scheduler that suits the 4P + 6E cores. It does not beat the GPU on large grids: the
fused Metal kernel is 1.33–1.36× faster at 2048² and 4096² (they tie at
1024²). The optimization log (six hypotheses tested one at a time, the ones that
did not pay off included, with flame graphs) is in [docs/CORE.md](docs/CORE.md).

**Roadmap and planners (C5, C6).** The rest of the Q2 pipeline is ported
too: `build_roadmap(..., builder="cpp")` builds every `Roadmap` field
identically, and `engine="cpp"` on `voronoi_plan`, `astar_plan` and
`weighted_astar_plan` returns **the same path, pixel for pixel, with the same
expansions, on all 57,400 non-RRT planner runs of the Q2 benchmark** (94 maps,
4,100 queries). The full benchmark runs on C++ with
`scripts/bench_plan.py --builder cpp --engine cpp`; RRT*, smoothing and the
path metrics stay in Python. End to end (all builds plus all queries,
interleaved in one session, on AC power) the C++ pipeline is **1.33×**
faster: 236 s against 314 s. Per query, the Voronoi planners gain 1.9–2.6×,
A* 1.4× and weighted A* 1.3×. The gain is modest because Numba already
compiles the same search loop, and keeping paths identical rules out a
faster priority queue (details in [docs/CORE.md](docs/CORE.md)).

## Q2: Voronoi roadmap vs A*, weighted A* and RRT*

94 maps (random obstacles, corridors, rooms, 50 MovingAI and 20 HouseExpo
maps), 4,100 queries per planner, robot radius 2 px; every path is graded by
an independent collision check (exact EDT), with zero failures.

**The baselines.** Grid A* (8-connected, no corner cutting) is the
shortest-path baseline. A planner that hugs walls by construction is an easy
target, so the study adds a **clearance-weighted A\*** of its own. Entering a
pixel costs step length × (1 + λ / clearance), using the same clearance
field the roadmap is built from. λ = 0 is plain A*, and larger λ pushes paths
away from walls. Every multiplier is ≥ 1, so the heuristic stays admissible
and each path is optimal for its weighted cost. This is the same idea as the
inflated costmaps that ROS 2 Nav2 planners search, so it's the closest thing
here to what deployed mobile robots use. It is swept over λ = 0.5–128 (clearance
keeps rising slowly up to λ = 128). The paired comparisons use λ = 64,
the same λ as the `best64` Voronoi variant. RRT* is a pure-Python sampling-planner
baseline, so only its path quality is comparable, not its time. Definitions:
[docs/Q2_HARNESS.md](docs/Q2_HARNESS.md).

![Clearance vs detour](docs/q2/q2_tradeoff.png)

| planner (raw paths) | length / A* (median) | mean clearance | min clearance | median query |
| --- | --- | --- | --- | --- |
| Grid A* | 1.00 | 16.6 px | 2.93 px | 1.12 ms |
| Weighted A*, λ = 64 | 1.11 | 26.5 px | 7.29 px | 5.28 ms |
| **Voronoi, `nearest`** (original) | 1.25 | 28.3 px | 6.80 px | **0.78 ms** |
| **Voronoi, `best64`** (joint join, weighted roadmap) | 1.18 | 28.4 px | 7.24 px | 3.96 ms |
| RRT* (pure Python, 656 of 820 solved) | 0.96 | 20.8 px | 3.31 px | 184 ms |

- **Against grid A\*, the claim holds:** minimum clearance at least A*'s in
  99.5% of queries, +70% mean clearance, 25% longer paths, and queries 1.5×
  faster once the roadmap is built.
- **Against a tuned weighted A\*, clearance is a tie** (equal or better in
  96.5% of queries) **and speed is the difference:** 1.5× faster per query
  overall, 2.4–2.7× on large maps, but slower on small houses.
- **Where Voronoi loses:** in 43 queries its narrowest point was more than
  2 px tighter than weighted A*'s (worst 16 px), mostly on street maps,
  where the roadmap treats an unwalled map edge as open space. Paths are
  2.1× longer on maps with 1 px doors.

The full write-up adds the narrow-passage supplement, the study's first
version and what changed, and how the roadmap is built.

## Q3: what segmentation errors do to path safety

Each true map is corrupted the way a segmentation model gets it wrong, every
planner plans on the corrupted map, and the path is graded on the true map:
19 maps, four error models, 39,900 planner runs plus 150,000 per-frame plans.

![Collision rate vs error level](docs/q3/q3_collision.png)

- **Errors that shrink the floor fail safe:** zero collisions at every
  level. They strand the robot instead.
- **Against wall errors, clearance pays.** With a 2 px leak into the walls,
  grid A* collides on 78% of queries against 36–40% for weighted A* and
  `best64`.
- **Against missed clutter, clearance hurts slightly.** When chair legs and
  poles vanish from the mask, the clearance planners route through the room
  centers where the furniture stands (45–65% collisions vs 30–37% for A*).
- **A temporal vote fixes isolated bad frames** (wall-leak collisions 14% →
  4% at 20% bad frames), but the IoU outlier gate is blind to the dangerous
  errors.

## Q4: real SAM 2 on first-person video

Three indoor TartanGround sequences (150 frames each, ground-truth floor
labels and poses). SAM 2 is prompted once and tracks the floor; each mask is
warped to a bird's-eye grid, planned on, and graded on the ground-truth
grid: 165,792 plans.

| collision % of plans (raw frames) | A* | weighted A* λ64 | Voronoi `nearest` | Voronoi `best64` | stranded |
| --- | --- | --- | --- | --- | --- |
| ground-truth grid (control) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SAM 2 tiny | 0.8 | 0.0 | 0.0 | **0.0** | 12.7 |
| SAM 2 small | 0.7 | 0.1 | 0.2 | **0.1** | 15.8 |

- **SAM 2 errs on the safe side.** It misses about 100× more floor than it
  invents, so it strands more than it crashes.
- **Every raw collision is one object:** a flat sign on a school floor that
  SAM calls floor for 15 frames. Grid A* cuts across it; the clearance
  planners pass at a distance.
- **Segmentation sets the speed:** SAM 2 is over 99% of the ~0.5 s frame; the
  warp, roadmap and plan together take about 4 ms.
- **Did not pay off on real masks:** eroding the mask, alternative
  mask-selection rules, and the temporal vote. The full write-up says why.

Caveat: the video is synthetic (Unreal-rendered), so this is an upper bound
on real-world accuracy.

## Design notes

- **One representation.** A Voronoi diagram is `nearest[H, W]` (int64): the
  flat index of each pixel's nearest site, or -1 if there are no sites.
- **Bit-identical backends.** Every backend compares the packed integer key
  `d2 * H*W + site`, so ties break the same way regardless of visit order or
  thread scheduling. (The int32 Metal kernel compares `(d2, site)`
  lexicographically instead, which gives the same order without 64-bit
  math.) Backends are checked against each other with
  `array_equal`, not a tolerance, which means a speedup in Q1 never comes with
  an accuracy caveat.
- **Error is measured on distance, not labels.** JFA can only choose among the
  sites it propagated to a pixel, so on exact ties it can pick a different, equally
  near site than the oracle. That is still a correct Voronoi assignment. (The
  first version of the property tests asserted label equality and caught this.)
- **One-sided error.** JFA can assign a site that is too far, never one that
  is too near. The tests check that bound directly against the oracle.
- **Two independent exact references.** The brute-force oracle (same tie-break
  rule) is itself checked against SciPy's Euclidean distance transform.
- **Generalized Voronoi diagram sites.** For an occupancy grid, the sites are obstacle
  pixels 4-adjacent to free space. Interior obstacle pixels never win a
  nearest-site query from free space.
- **OpenMP clash.** On macOS, Numba's default OpenMP threading layer and the
  libomp bundled with PyTorch abort the process when both load
  (`OMP: Error #15`). Numba is pinned to its `workqueue` layer; override it
  with `NUMBA_THREADING_LAYER`.
- **Fail loudly.** Unknown config keys, backends and variants raise errors before a
  sweep starts.

## Layout

```
src/voronav/
  config.py            dataclass configs, strict YAML loading
  maps.py              synthetic maps, MovingAI .map + image-mask loaders, boundary sites
  voronoi/
    common.py          representation, tie-break, step schedules, distance
    oracle.py          brute-force exact diagram
    jfa_numpy.py       reference JFA
    jfa_numba.py       multithreaded CPU JFA (dynamic or static row scheduling)
    jfa_torch.py       fused int32 Metal kernel on MPS; eager int64 on CPU / CUDA
  planning/
    roadmap.py         GVD extraction, frame-aware obstacle labels, piece bridging
    grid_search.py     Numba A* / multi-source Dijkstra, 8-connected, no corner cutting
    planners.py        Voronoi roadmap (join / roadmap-weight variants), grid A*,
                       clearance-weighted A*, RRT* (baseline)
    smoothing.py       line-of-sight shortcutting, applied equally to every planner
    metrics.py         length / clearance / smoothness against the exact EDT
  map_sources.py       map registry: synthetic generators (incl. cluttered_room) + MovingAI / image / HouseExpo dirs
  corruption.py        Q3 segmentation-error models + mask error stats
  temporal.py          Q3 bad-frame sequences + causal temporal filter
  vision/              Q4: dataset loader, bird's-eye homography, SAM 2 floor
                       segmentation, ego-motion alignment
  demo.py, cli.py      the `voronav demo` command (offline GIF)
configs/               debug.yaml (seconds), bench_quick.yaml (~10 s),
                       bench_q1.yaml (full Q1 sweep, heavy), bench_q2_quick.yaml,
                       bench_q2.yaml (full Q2 study), bench_q2_narrow.yaml,
                       bench_q3_quick.yaml, bench_q3.yaml (full Q3 study),
                       bench_q4.yaml (Q4 study), debug_*.yaml (test fixtures)
scripts/               bench_jfa.py (harness -> JSONL), plot_q1.py (figures),
                       probe_mps.py (why eager MPS was slow), plan_demo.py (Q2 figure),
                       fetch_maps.py (benchmark maps, see docs/DATA.md),
                       bench_plan.py / plot_q2.py / summarize_q2.py (Q2 study),
                       bench_q3.py / plot_q3.py / summarize_q3.py (Q3 study),
                       fetch_q4_data.py / fetch_sam2.py / time_sam2.py (Q4 setup),
                       bench_q4.py / plot_q4.py / summarize_q4.py (Q4 study),
                       demo.py (wrapper for `voronav demo`),
                       check_plan_parity.py (Python vs C++ planners on a config)
tests/                 property, cross-backend, loader, config, end-to-end,
                       Python-vs-C++ parity (JFA, roadmap, planners)
core/                  the optional C++20 core, its own pip package (voronav-core)
  include/voronav/     grid, jfa, oracle, thread_pool, labeling, roadmap,
                       grid_search, planners
  src/, python/        implementations and the pybind11 module `voronav._core`
  tests/, bench/       GoogleTest suite and Google Benchmark
docs/                  Q1–Q4_RESULTS.md (full write-ups), CORE.md (C++ design and
                       optimization log), *_HARNESS.md, DATA.md, figures, runs/ (raw data)
```

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,torch]"
.venv/bin/python -m pytest -q                                          # ~16 s
.venv/bin/python scripts/bench_jfa.py --config configs/bench_quick.yaml # ~10 s, light
.venv/bin/python scripts/plan_demo.py --out docs/q2                     # ~2 s
```

**Optional C++ core.** `core/` holds the C++20 port (see "C++ core"
above), packaged separately so the install above never needs a compiler. With CMake and Ninja
installed, `.venv/bin/pip install -e ./core` adds it; see
[`core/README.md`](core/README.md).

The full Q1 study (`configs/bench_q1.yaml`) is about 5,000 diagrams and over
30 minutes of all-core load. On a fanless laptop, run it once, plugged in; it
pauses 2 s between rows to limit thermal-throttling bias:

```bash
.venv/bin/python scripts/bench_jfa.py --config configs/bench_q1.yaml
.venv/bin/python scripts/plot_q1.py runs/bench_q1/results.jsonl --out docs/q1
```

The Q2 study needs the benchmark maps (`scripts/fetch_maps.py`, about 64 MB;
see `docs/DATA.md`). The main sweep takes about 17 minutes and the
narrow-passage supplement about 7, mostly single-core:

```bash
.venv/bin/python scripts/bench_plan.py --config configs/bench_q2.yaml
.venv/bin/python scripts/plot_q2.py runs/bench_q2/results.jsonl --out docs/q2
.venv/bin/python scripts/summarize_q2.py runs/bench_q2/results.jsonl > docs/q2/q2_summary.md
```

With the C++ core installed, `--builder cpp --engine cpp` runs the roadmap
builds and grid planners in C++ with identical rows (RRT* stays in Python);
`scripts/check_plan_parity.py --config configs/bench_q2.yaml` checks that.

The Q3 study takes about 11 minutes:

```bash
.venv/bin/python scripts/bench_q3.py --config configs/bench_q3.yaml
.venv/bin/python scripts/plot_q3.py runs/bench_q3/results.jsonl --out docs/q3
.venv/bin/python scripts/summarize_q3.py runs/bench_q3/results.jsonl > docs/q3/q3_summary.md
```

Q4 needs the vision extra (SAM 2, built without CUDA; see
[`docs/Q4_SAM.md`](docs/Q4_SAM.md)), its weights (about 340 MB) and the
TartanGround subset (about 250 MB). The study takes about 23 minutes; the
demo needs no ground truth:

```bash
.venv/bin/python scripts/fetch_q4_data.py && .venv/bin/python scripts/fetch_sam2.py
.venv/bin/python scripts/bench_q4.py --config configs/bench_q4.yaml
.venv/bin/python -m voronav demo data/raw/q4/AbandonedSchool_P1001 --out docs/q4/demo.gif
```

## Testing

876 tests, about 41 s with the C++ core installed (1 skipped without SAM 2
weights), on a laptop with no downloads. The Python-vs-C++ parity tests take
most of that; the rest run in about 15 s. The C++ core has its own 134 GoogleTest tests, which CI
also runs under ASan/UBSan and TSan. Every property test
runs on every available backend (NumPy, Numba, PyTorch CPU, and MPS or CUDA
when present).

- **Oracle:** matches SciPy's EDT exactly; the tie-break is hand-checked;
  chunking has no effect on the result.
- **JFA properties:** a single site gives an exact result; every pixel is
  assigned to a real site; each site maps to itself; error is one-sided;
  degenerate shapes (1×1, 1×N, N×1) are handled; the error rate is pinned on
  fixed seeds, and the extra pass in `jfa+1` never increases it.
- **Cross-backend:** Numba, Torch CPU and Torch MPS match the NumPy reference
  bit for bit on sparse, dense and obstacle maps for every variant. Numba
  gives the same output at any thread count, schedule and chunk size. Both
  MPS paths (the fused Metal kernel and eager int64) are tested separately,
  including on a site lattice full of exact ties.
- **Grid search:** A* path costs match SciPy's csgraph Dijkstra on the same
  graph (an independent oracle). Also covered: no corner cutting, the
  nearest-target Dijkstra, and unreachable goals.
- **Roadmap:** the corridor skeleton is exactly the centerline; the roadmap
  passes through a door between two rooms; there is one connected piece per free
  region; the robot radius is respected; obstacles touching the border are labeled
  separately; bridging and fragment-dropping are checked by hand.
- **Planners:** a corridor end-to-end test with a known answer. A* runs
  straight along the wall (109 px, clearance 2), while Voronoi follows the
  centerline (clearance ≥ 7) and is longer. Every planner's path is
  collision-free under the independent check; A* is never beaten on grid
  length; RRT* is reproducible from its seed.
- **End to end:** the benchmark harness and the plotting script run on the debug config
  and produce well-formed rows and figures.

## References

- Rong & Tan, "Jump Flooding in GPU with Applications to Voronoi Diagram and
  Distance Transform", I3D 2006 (JFA, and the JFA+1 / 1+JFA variants)
- Aurenhammer, "Voronoi Diagrams — A Survey of a Fundamental Geometric Data
  Structure", ACM Computing Surveys 1991
- Choset & Burdick, "Sensor-Based Exploration: The Hierarchical Generalized
  Voronoi Graph", IJRR 2000 (generalized Voronoi diagram roadmaps)
- Sturtevant, "Benchmarks for Grid-Based Pathfinding", IEEE TCIAIG 2012
  (MovingAI maps)
- Karaman & Frazzoli, "Sampling-based Algorithms for Optimal Motion
  Planning", IJRR 2011 (RRT*)
- Attali & Montanvert, "Computing and Simplifying 2D and 3D Continuous
  Skeletons", CVIU 1997; Shaked & Bruckstein, "Pruning Medial Axes", CVIU 1998
  (object-angle pruning)
- Kirillov et al., "Segment Anything", ICCV 2023; Ravi et al., "SAM 2", 2024
- TartanGround (CMU AirLab, ETH), IROS 2025, CC BY 4.0 (Q4 video and labels);
  built on TartanAir, Wang et al., IROS 2020

## License

The code in this repository is MIT-licensed; see [`LICENSE`](LICENSE).

Third-party material keeps its own terms:
- **Datasets are not redistributed.** The fetch scripts download them from
  their sources: MovingAI, HouseExpo and TartanGround (licenses and
  attribution in [`docs/DATA.md`](docs/DATA.md) and
  [`docs/Q4_DATA.md`](docs/Q4_DATA.md)).
- **`docs/q4/demo.gif`** contains frames from TartanGround © Carnegie Mellon
  University AirLab, used under CC BY 4.0.
- **SAM 2** (code and checkpoints) is Apache-2.0 and is installed separately,
  not vendored ([`docs/Q4_SAM.md`](docs/Q4_SAM.md)).
