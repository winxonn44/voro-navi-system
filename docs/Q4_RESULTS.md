# Q4 results: real SAM 2 on first-person video

Summary and context: the [README](../README.md).

**Question:** is SAM 2 on first-person video accurate enough to plan on,
and how fast does it run offline on a fanless M4 MacBook Air?

**Setup:** 3 indoor sequences from TartanGround (a hospital, an abandoned
school, an office; 150 frames each; robot camera at 0.6–1.4 m; CC BY 4.0),
which come with ground-truth floor labels and exact camera poses. SAM 2 is
prompted once on the first frame (positive points low on the floor, negative
points in the upper corners) and tracks the floor with its video memory.
Each mask goes through a flat-ground homography to a bird's-eye grid (5 cm
cells, 5 m ahead × 8 m wide; unseen = obstacle). Planners plan on SAM's grid
and are graded on the ground-truth grid, exactly as in Q3. Conditions: SAM
2 tiny vs small × 2 mask-selection rules × erosion 0 or 2 px × raw frames vs
an ego-motion-aligned temporal vote. Result: 165,792 graded plans in
23 minutes. Details and caveats: [`docs/Q4_HARNESS.md`](Q4_HARNESS.md);
tables: [`docs/q4/q4_summary.md`](q4/q4_summary.md); data and SAM setup:
[`docs/Q4_DATA.md`](Q4_DATA.md), [`docs/Q4_SAM.md`](Q4_SAM.md).

| | SAM 2 tiny | SAM 2 small |
| --- | --- | --- |
| image IoU vs ground truth (mean) | 0.964 | 0.969 |
| falsely free floor (the dangerous error), image | 0.01% | 0.04% |
| floor missed (fails safe), image | 3.6% | 3.0% |
| bird's-eye IoU | 0.916 | 0.933 |
| end-to-end latency, median / p90 | **527 / 608 ms** | 637 / 718 ms |

**1. SAM 2 errs on the safe side.** It misses about 100× more floor than it
invents. By Q3's results, that means it strands more than it crashes.

**2. The planner still matters.** Collision % of plans, raw frames,
erosion 0:

| | A* | weighted A* λ64 | Voronoi `nearest` | Voronoi `best64` | stranded |
| --- | --- | --- | --- | --- | --- |
| ground-truth grid (control) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SAM 2 tiny | 0.8 | 0.0 | 0.0 | **0.0** | 12.7 |
| SAM 2 small | 0.7 | 0.1 | 0.2 | **0.1** | 15.8 |

Every raw SAM collision traces to one object: a flat sign lying on the
school corridor's floor, which SAM calls floor for 15 consecutive frames.
That's Q3's thin-obstacle miss, met in the wild. Grid A* cuts across it,
and the clearance-aware planners keep their distance and pass. (Whether a
flat sign is an obstacle at all is arguably a labeling question.)

**3. SAM's leaks are much milder than Q3's worst case.** Q3's uniform 3 px
leak caused 45–90% collisions. SAM's leaks touch only 1–2% of the boundary
and stay local. A single camera view is also nearly "star-shaped" around the
robot, so short paths to visible goals rarely graze a boundary.
`q4_on_q3.png` places SAM's frames on Q3's curves.

**4. What did not pay off on real masks:**
- *Erosion* (Q3's "err toward shrinking"). SAM already errs that way.
  Eroding 2 px removes almost no false floor but raises stranding by 7–10
  points. The recommended setting is erosion 0.
- *Mask-selection rule.* For tiny, SAM's top-scoring mask already was the
  largest consistent one on all 3 sequences. The "part instead of whole"
  failure didn't occur with these prompts.
- *Temporal vote.* It can't fix a sustained error (the sign held the
  majority), and its warp across frames costs about 4–6 points of stranding.
  SAM 2's own video memory already provides most of the temporal consistency.

**5. The leak gate Q3 asked for works on leaks, not clutter.** On injected
3 px leaks under real camera motion, the new "added floor near the boundary"
gate catches 65% at 88% precision, where Q3's IoU gate catches 8%. Neither
gate sees a vanished thin obstacle.

**6. Segmentation sets the speed.** SAM 2 is more than 99% of the frame
time. The bird's-eye warp, JFA roadmap and Voronoi plan together take about
4 ms. A tracking dropout happened once: tiny lost the hospital floor for 2
frames after a sharp turn, which stranded the robot safely, and recovered.

**Caveats:** synthetic Unreal-rendered video (clean textures, no blur, so
this is an upper bound on real-world accuracy); 3 sequences of 15 s, so one
object can dominate a rate; ground-truth poses instead of odometry for the
vote; flat-floor assumption; goals limited to visible floor 2–4.5 m away.
The natural follow-up is real RGB-D video (ScanNet, which requires its
terms of use to be signed) or the user's own recordings.
