# Q1 results: JFA across backends, threads and grid sizes (Apple M4, 10 cores)

Summary and context: the [README](../README.md).

`configs/bench_q1.yaml` as committed: 4 grid sizes × 3 site densities × 4
variants × 15 backend configs (NumPy; Numba at 1–10 threads with static and
dynamic row scheduling; PyTorch CPU and MPS) = 720 rows, median of 5 runs
after 2 warmups. Raw data: `docs/runs/q1_results.jsonl`. The first run, from
before the fixes below, is kept in `docs/runs/q1_results_v1.jsonl`.

![JFA time per diagram](q1/q1_throughput.png)

| `jfa+1`, 2048², 0.001 sites/px | first run | now | vs NumPy (now) |
| --- | --- | --- | --- |
| NumPy reference | 4165 ms | 4144 ms | 1× |
| PyTorch CPU (eager int64) | 2848 ms | 3140 ms | 1.3× |
| Numba, 1 thread | 334 ms | 330 ms | 13× |
| Numba, 10 threads, dynamic rows | (8 threads static: 90 ms) | 72 ms | 58× |
| **PyTorch MPS (fused Metal kernel)** | 1478 ms (eager int64) | **15 ms** | **276×** |

All of these produce the same output, bit for bit (`tests/test_backends_agree.py`).

**The GPU was slow because of unfused ops plus emulated 64-bit division.
Allocation was not the problem.** Both hypotheses from the first run were
measured one at a time (`scripts/probe_mps.py`, output in
`docs/runs/q1_mps_probe.json`, 2048², `jfa+1`):

| implementation | time | what changed |
| --- | --- | --- |
| eager PyTorch, int64 (old backend) | 1441 ms | 141 aten ops per pass, each a full-grid kernel |
| eager PyTorch, int32 | 825 ms | same ops, half the bytes |
| `torch.compile` of the int64 pass | 142 ms | ops fused by Inductor, still int64 math |
| fused Metal kernel, int64 storage + int64 math | 158 ms | one kernel per pass, packed int64 key |
| … int64 storage, a single int64 division per pixel | 45 ms | coordinates split with int32 division |
| … int64 storage, int32 math | 16 ms | no 64-bit arithmetic at all |
| **fused Metal kernel, int32 (new backend)** | **14 ms** | int32 storage and math |

- *Allocation (H2): rejected as stated.* Writing into a preallocated `out=`
  tensor is no faster than allocating (int32 add: 0.85 vs 0.90 ms). PyTorch's
  caching allocator makes allocation cheap. The real cost is what those
  temporaries imply: about 141 separate kernels per pass, each streaming whole
  grids through memory. Every eager op takes about the same time whatever it
  computes (add, floor-divide and remainder are all about 1.4 ms in int64), so
  the eager path is bandwidth-bound. Fusing the work into one kernel gives about 9×.
- *int64 (H1): confirmed, but only for division.* In eager mode int64 costs
  exactly its bytes: 1.7× over int32, with no sign of emulation. Inside a fused
  kernel, where memory traffic no longer dominates, int64 storage costs only
  10% (16 vs 14 ms). But 64-bit integer division and modulo are emulated on
  the Apple GPU: one per pixel triples the pass time, and the ten in the
  packed-key kernel make it 11× slower. `torch.compile` lands at the same
  ~145 ms for the same reason.
- *The fix:* one Metal kernel per pass (`torch.mps.compile_shader`) that
  keeps site indices and distances in int32. It compares `(d2, site)`
  lexicographically instead of building the packed int64 key, which orders
  candidates exactly the same way. Output is converted back to int64, so the
  API is unchanged. Grids over 2³¹ pixels or 46340 px per side fall back to
  the eager int64 path (`jfa_torch.fused_supported`). At 256² and 512² the
  GPU sits at a ~1.2 ms floor of launch and sync overhead, which is still
  slightly faster than Numba at 256² (1.3 ms).

![Numba strong scaling](q1/q1_scaling.png)

**The 6-thread dip was load imbalance from static row splitting. Dynamic
scheduling removes it.** With `prange`'s static split, speedup at 2048² rises
to 3.3× at 4 threads, falls to 3.1× at 6, and ends at 3.6× at 10. The M4 has 4
performance and 6 efficiency cores, and each thread gets the same number of
rows, so the efficiency-core threads finish last. The fix that looks obvious
does nothing: `numba.set_parallel_chunksize` still gave every thread exactly
H / threads rows on both the workqueue and OpenMP layers, and timings did not
change. (A compute-only kernel with no memory traffic shows no dip, so the
efficiency cores fall further behind on JFA's memory-heavy passes.) The Numba
backend now claims rows 4 at a time from a shared atomic counter (an LLVM
`atomicrmw` through `numba.extending.intrinsic`), so faster cores take more
rows. Speedup is now monotonic: 3.4× at 4, 3.8× at 6, 4.1× at 8, 4.6× at 10
(72 ms). Chunks of 1, 4 and 16 rows measured within noise. The Amdahl fit
(p = 0.875) describes the dynamic curve reasonably; what remains is the
efficiency cores being slower, not a serial fraction.

![JFA error by variant](q1/q1_error.png)

**Error:** plain JFA gets the distance wrong at 1.6e-4 of pixels at the highest
density, with the worst pixel off by 3.4 px. One extra k=1 pass helps more when
it runs *first*: `1+jfa` leaves 1.2e-6 versus 6.7e-6 for `jfa+1` at the same
cost. `jfa+2` was exact on every instance measured here (one seed per
configuration), but it is not exact in general: on many small random grids it
gets about 9e-6 of pixels wrong, mostly at low density (see the C1 results in
[core/README.md](../core/README.md)). The roadmap default should be `1+jfa` or `jfa+2`, with the
choice made in Q2 by whether the residual error changes paths.

Caveats: one seed, one machine, and laptop timings are sensitive to thermal
throttling and background load.
