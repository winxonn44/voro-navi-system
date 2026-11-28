# voronav-core

The optional C++20 core of voronav: the JFA Voronoi engine, GVD roadmap and
grid planners, ported from the Python package and callable from it with
`backend="cpp"`. It is a separate pip package (`voronav-core`) in the same
repository, so `pip install -e .` for the main package stays pure Python and
never needs a compiler.

**Status: checkpoint C6 (planners), the last core checkpoint.** The grid
search (`search`, `roadmap_search` in `grid_search.hpp`) and the planners
(`voronoi_plan` with both join modes, `astar_plan`, `weighted_astar_plan` in
`planners.hpp`) are ported: on every non-RRT query of the Q2 benchmark they
return the same path as the Python, pixel for pixel, with the same expansions,
and Python selects them with `engine="cpp"` on each planner (`q2.engine: cpp`
or `--engine cpp` in `scripts/bench_plan.py`). RRT*, smoothing and path metrics
stay in Python. C5 ported `build_roadmap` (`roadmap.hpp`, `labeling.hpp`):
every `Roadmap` field equals the Python builder's exactly on the 94 Q2 maps,
selected with `build_roadmap(occ, ..., builder="cpp")`. Details and timings:
[docs/CORE.md](../docs/CORE.md).

The C++ API has the `Grid` /
`GridView` types, JFA (`init_nearest`, `step_schedule`, `run_steps`,
`distance_sq` in `jfa.hpp`), the brute-force oracle (`brute_force` in
`oracle.hpp`) and a reusable `ThreadPool` with static and dynamic row
schedules (`thread_pool.hpp`). `run_steps(init, steps, pool, schedule,
chunk, kernel)` is serial with `pool == nullptr` and gives the same bits for
every thread count, schedule, chunk and kernel. C4 added three kernels
(`Kernel::Split`, `Kernel::Packed`, and `Kernel::Auto`, which is the default)
next to the C1 one (`Kernel::Reference`); the default is about 3× faster than
the reference kernel serially and at 10 threads. All of it is bound to Python
(`voronav_core.<name>`), and `make_runner(..., backend="cpp", threads=...,
schedule=...)` runs it, bit-identical to the NumPy reference
(`tests/test_cpp_parity.py`). Timings, the optimization log, pool overhead
and strong scaling are in [docs/CORE.md](../docs/CORE.md).

## Layout

```
core/
├── CMakeLists.txt          # library, tests, benchmarks, Python module
├── pyproject.toml          # scikit-build-core; distribution "voronav-core"
├── include/voronav/        # public headers: grid.hpp, jfa.hpp, oracle.hpp, thread_pool.hpp, roadmap.hpp, labeling.hpp, grid_search.hpp, planners.hpp, version.hpp
├── src/                    # .cpp files matching the headers
├── tests/                  # GoogleTest (ctest)
├── bench/                  # Google Benchmark
└── python/
    ├── bindings.cpp        # pybind11 module voronav_core._core
    └── voronav_core/       # Python package wrapping _core
```

Python imports it as `voronav_core` (the compiled extension is
`voronav_core._core`). It is not `voronav._core` because the main package is
built by hatchling and should not depend on a compiled file inside it.

## Requirements

- A C++20 compiler: Apple Clang 15+ (Xcode), GCC 13+ or Clang 17+.
- CMake ≥ 3.24 and Ninja. On macOS: `brew install cmake ninja` (and
  optionally `ccache`, which the build picks up automatically).
- Network access on the first configure: GoogleTest v1.17.0, Google Benchmark
  v1.9.4 and pybind11 v3.0.1 are fetched with CMake `FetchContent` at pinned
  tags.

No OpenMP: Apple Clang does not ship it. Threads use `std::thread` (Xcode 15's libc++ has no `std::jthread`).

## Build and test the C++ alone

From the repository root:

```bash
cmake -S core -B core/build -G Ninja
cmake --build core/build
ctest --test-dir core/build --output-on-failure
```

`compile_commands.json` lands in `core/build/` for clangd and clang-tidy.
Run the benchmarks with `core/build/bench/core_bench`; for timings use a
`Release` build and `scripts/bench_core_kernels.py`, which runs each
configuration in its own process with cool-downs and saves raw JSONL
(docs/CORE.md, "Optimization log").

CMake options (all `-D...=ON/OFF`):

| Option | Default | Meaning |
| --- | --- | --- |
| `VORONAV_BUILD_TESTS` | ON (OFF under pip) | GoogleTest suite |
| `VORONAV_BUILD_BENCH` | ON (OFF under pip) | Google Benchmark suite |
| `VORONAV_BUILD_PYTHON` | OFF (ON under pip) | pybind11 module |
| `VORONAV_WERROR` | OFF | `-Werror` (CI turns it on) |
| `VORONAV_SANITIZE` | empty | e.g. `address,undefined` or `thread` |

Warnings are `-Wall -Wextra -Wpedantic -Wconversion -Wshadow` on voronav's own
targets only, never on fetched dependencies.

Sanitizer builds, as CI runs them:

```bash
cmake -S core -B core/build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DVORONAV_SANITIZE=address,undefined
cmake --build core/build-asan && ctest --test-dir core/build-asan --output-on-failure
```

## JFA: conventions and C1 results

`run_steps` is a direct port of `_pixel` in `src/voronav/voronoi/jfa_numba.py`,
serial and double-buffered (each pass reads one buffer and writes the other).
Candidates are compared by the pair `(d2, site)` lexicographically, which is
the order of Python's packed key `d2 * H*W + site` without the multiplication,
so it cannot overflow (the packed int64 key overflows past about 46,340 px per
side). All coordinate and distance arithmetic is int64. Inputs to `run_steps`
and `distance_sq` are validated once (every entry `-1` or in `[0, H*W)`), and
a bad one throws `std::invalid_argument`.

**Oracle agreement.** `OracleAgreement.ThousandRandomGrids` runs every variant
against `brute_force` on 1,000 seeded random grids: sides uniform in 1–64 (so
mostly non-square, many odd or 1 wide), plus 80 grids at 96–128 per side; site
densities 0.2%, 1%, 5%, 20% and 60%, Bernoulli per cell (so some grids have no
sites at all). 1,953,113 pixels in total. The grids are drawn with the
portable helpers in `tests/test_random.hpp`, not `std::uniform_int_distribution`
or `std::bernoulli_distribution`, whose output differs between libc++ (macOS)
and libstdc++ (Linux); `TestRandom.DrawsArePinned` pins the draws, so every
platform tests the same grids. Every variant keeps the invariants of
`tests/test_jfa_properties.py` on every pixel, and that is asserted exactly:
assigned iff a site exists, only to a real site, sites keep themselves, never
closer than the true nearest site.

**`jfa+2` is not exact.** On this set of 1,000 grids it happens to get every
distance right, but that is luck, not a property. Before the draws were made
portable, the Linux CI jobs drew a different 1,000 grids and `jfa+2` got 4
pixels wrong. The Python reference (the same algorithm, bit-identical) got 190
pixels wrong in 31 of 18,334 random grids of the same kind, a rate of about
9e-6, concentrated at low site density.
The smallest case with two sites is 12 × 13 with sites at flat indices 39 and
151: pixel 12 keeps site 39 (d2 = 153) although site 151 is closer (d2 = 137).
An exhaustive search found no smaller two-site grid with a `jfa+2` error.
`OracleAgreement.JfaPlus2MinimalCounterexample` pins the exact wrong pixels of
every variant on that grid (`jfa` 10, `jfa+1` 6, `jfa+2` 1, `1+jfa` 0, the same
as `jfa_numpy` gives), so it doubles as a C++/Python parity anchor for C2. The
`jfa+2` rate is therefore only bounded (< 1e-4), not asserted to be zero.

Residual error, measured as in Q1 (fraction of pixels whose distance differs
from the oracle's); recorded, not asserted beyond `jfa < 1%`, `jfa+2 < 1e-4`
and `jfa+1 <= jfa`:

| Variant | 0.2% | 1% | 5% | 20% | 60% | All 1,000 grids |
| --- | --- | --- | --- | --- | --- | --- |
| `jfa` | 9.6e-5 | 2.5e-4 | 8.2e-4 | 9.8e-4 | 0 | **3.0e-4** (588 px) |
| `jfa+1` | 1.8e-5 | 2.4e-5 | 5.5e-5 | 0 | 0 | 2.0e-5 (39 px) |
| `jfa+2` | 0 | 0 | 0 | 0 | 0 | 0 (about 9e-6 in general, see above) |
| `1+jfa` | 3.0e-6 | 4.6e-6 | 0 | 0 | 0 | 2.6e-6 (5 px) |

These are small grids (median side about 32), so the numbers are not directly
comparable to Q1's large-grid rates (plain `jfa` at most 1.6e-4 per
configuration there), but the ordering is the same: `1+jfa` beats `jfa+1` at
the same cost, and `jfa+2` has the lowest error.

The test takes 0.7 s in the default RelWithDebInfo build, about 15 s under
ASan+UBSan (Debug) and about 28 s under TSan (Debug) on the M4 Air; the whole
suite is 36 tests.

**First serial timing** (`BM_RunStepsSerial`, one `run_steps` call including
its copy of the input, 1% sites, `jfa+2`; median of 20 repetitions, Apple Clang
17, RelWithDebInfo `-O2`, M4 MacBook Air on AC power):

| Size | Passes | Median | Stddev |
| --- | --- | --- | --- |
| 256² | 10 | 5.5 ms | 0.03 ms |
| 512² | 11 | 28.4 ms | 0.7 ms |

This is the unoptimized baseline of design doc A7 #1: one thread, bounds
checks on every candidate and an int64 division per candidate. It is still
available as `Kernel::Reference` (`BM_JfaKernel/<v>/<d>/1/...`);
`BM_RunStepsSerial` now runs the default kernel, so its numbers since C4 are
not comparable with this table. The C4 kernels and the comparison with NumPy,
Numba and Metal are in [docs/CORE.md](../docs/CORE.md).

## Install into Python

Into the same virtual environment as the main package, from the repository
root:

```bash
.venv/bin/pip install -e ./core
.venv/bin/python -c "import voronav_core; print(voronav_core.version())"
.venv/bin/python -m pytest -q tests/test_core.py
```

This is a scikit-build-core editable install: the Python files are used from
`core/python/voronav_core/`, and the compiled `_core` extension is built once
into `core/build-py/` and installed into the venv. **After changing any C++,
run the same `pip install -e ./core` again**; the build directory is kept, so
the rebuild is incremental. `tests/test_core.py`, `tests/test_cpp_parity.py`,
`tests/test_cpp_roadmap_parity.py` and `tests/test_cpp_planner_parity.py` skip
when `voronav-core` is not installed, and the
backend-parametrized tests (`tests/conftest.py`) include `cpp-cpu` only when
it is.

The JFA bindings take NumPy arrays **without copying**: `sites` must be a
C-contiguous, aligned 2D `bool` or `uint8` array, `nearest`/`init` a
C-contiguous, aligned 2D `int64` array. Anything else (a strided slice,
Fortran order, `int32`, a byte-swapped dtype, a list) raises `ValueError`
rather than being converted silently; pass `np.ascontiguousarray(a,
dtype=np.int64)` if you mean to copy. Results are new `int64` arrays that own
the C++ buffer (the `Grid` is moved into a capsule, no copy). The functions
release the GIL while they compute.

```python
import voronav_core as core
init = core.init_nearest(sites)                        # sites: bool [H, W]
steps = core.step_schedule(*sites.shape, "jfa+2")
out = core.run_steps(init, steps)                      # serial
out = core.run_steps(init, steps, threads=10, schedule="dynamic", chunk=4)  # same bits
out = core.run_steps(init, steps, kernel="reference")  # the C1 kernel, same bits
core.resolve_kernel(*sites.shape)                      # 'packed' (or 'split' above 32767 px)
```

`run_steps` options (all give identical output):

| Option | Values | Default | Meaning |
| --- | --- | --- | --- |
| `threads` | `1`, `n > 1`, `None` | `1` | `1` is the serial path; `n` uses a pool of `n` threads that the module creates on first use and keeps for later calls (one per thread count); `None` uses `core.hardware_threads()`. |
| `schedule` | `"dynamic"`, `"static"` | `"dynamic"` | Dynamic: participants claim `chunk` rows at a time from a shared atomic counter. Static: equal contiguous blocks. Dynamic is faster on the M4's mixed P/E cores (static is 15–25% slower at 10 threads). |
| `chunk` | `>= 1` | `4` | Rows per dynamic claim. Ignored by static. 1–8 are equally fast at 1024² and 2048²; 16–32 are slightly slower at 10 threads (docs/CORE.md, H3). |
| `kernel` | `"auto"`, `"packed"`, `"split"`, `"reference"` | `"auto"` | `packed`: an internal int32 layout storing a site as `(y << 16) \| x` (no division to decode), with branch-free, vectorized loops for every row segment. Only for sides ≤ 32,767 px; raises `ValueError` above. `split`: the flat int64 layout with the interior/border split (no bounds checks). `reference`: the C1 kernel. `auto` is `packed` when both sides fit and `split` otherwise. |

In `make_runner`, `threads=None` means all cores, as for Numba, and the
kernel is always `auto`.

In C++ the same options are the trailing arguments of `run_steps(init,
steps, pool, schedule, chunk, kernel)`. `ThreadPool(n, WorkerQos)` also takes
a worker QoS class (`WorkerQos::UserInteractive` sets
`QOS_CLASS_USER_INTERACTIVE` on macOS workers). It is a measured non-win
(docs/CORE.md, H5), so the Python module doesn't expose it.

To uninstall: `.venv/bin/pip uninstall voronav-core`.

## Roadmap

```python
import voronav_core as core
from voronav.planning.roadmap import build_roadmap

rm = build_roadmap(occ, robot_radius=2.0, bridge_lam=64.0, builder="cpp")  # a Roadmap
d = core.build_roadmap(occ, robot_radius=2.0, bridge_lam=64.0, threads=10) # a dict of the fields
```

The C++ builder's default `threads` is 1; `builder="cpp"` runs on all cores.
`threads`, `schedule` and `chunk` apply to the JFA passes and do not change the
result. `core/include/voronav/roadmap.hpp` lists the parity rules (labels numbered
in scan order, SciPy's spanning-tree tie order, the exact heap,
`-ffp-contract=off`); `tests/test_cpp_roadmap_parity.py` checks them against the
Python on the Q2 maps and random inputs.

## Planners

```python
from voronav.planning import astar_plan, voronoi_plan, weighted_astar_plan

res = voronoi_plan(rm, start, goal, join="best", join_lam=16, roadmap_lam=16, engine="cpp")
res = astar_plan(rm.safe, start, goal, engine="cpp")
res = weighted_astar_plan(rm.safe, rm.clearance, start, goal, 16.0, engine="cpp")
```

Each returns the same `PlanResult` as `engine="python"` (path, expansions and
`info`), with `plan_s` timed around the C++ call. The planners work on any
`Roadmap`, from either builder. `voronav_core.search` and
`voronav_core.roadmap_search` take the arguments of
`grid_search.search` / `roadmap_search` and return tuples. In C++:
`search(passable, SearchQuery)`, `roadmap_search(...)`, and
`voronoi_plan(RoadmapView, start, goal, VoronoiParams)`, `astar_plan`,
`weighted_astar_plan` (`planners.hpp`). Exact parity rests on the heap ported
from Numba (the pop order of equal keys), the same move and cost expressions,
and `-ffp-contract=off` for `grid_search.cpp` and `planners.cpp`;
`tests/test_cpp_planner_parity.py` and `scripts/check_plan_parity.py` check it.
Two differences on invalid input: a start or goal outside the grid raises
`ValueError` where NumPy would wrap a negative index or raise `IndexError`.
Run the Q2 benchmark on C++ with:

```bash
.venv/bin/python scripts/bench_plan.py --config configs/bench_q2.yaml --builder cpp --engine cpp
```

## Formatting and static analysis

`.clang-format` (Google style, 100 columns) and `.clang-tidy` (`bugprone-*`,
`performance-*`, `modernize-*`, `cppcoreguidelines-*`, with the exclusions
explained in the file) live in this folder. Neither tool ships with Xcode;
`brew install clang-format` gives the formatter, and clang-tidy comes with
`brew install llvm`.

```bash
clang-format -i core/include/voronav/*.hpp core/src/*.cpp core/tests/*.cpp core/bench/*.cpp core/python/*.cpp
clang-tidy -p core/build core/src/*.cpp core/tests/*.cpp
```

## CI

`.github/workflows/core.yml` (design doc A9):

- **build-test**: macOS 14 arm64 (Apple Clang), Ubuntu 24.04 with GCC and with
  Clang; configure with `-Werror`, build, `ctest`, then install both packages
  and run the full pytest suite.
- **sanitizers**: Ubuntu Clang, ASan+UBSan build and TSan build, each running
  `ctest`.
- **lint**: clang-format check on every C++ file, clang-tidy on changed files.
- **bench-smoke**: the benchmarks at 256² on macOS, to catch crashes.

All jobs use ccache.
