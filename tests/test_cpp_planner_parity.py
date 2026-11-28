"""Cross-language parity of the planners: the C++ core (checkpoint C6) against
grid_search.py and planners.py, exactly. Paths are compared pixel for pixel,
costs and expansions with ==, on random grids (tie-heavy unit costs and
weighted ones) and on every query of configs/bench_q2_quick.yaml.
scripts/check_plan_parity.py runs the same comparison on the full Q2 config.

Skipped when the core is not installed.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from voronav.config import load_q2_config
from voronav.map_sources import expand_all, two_rooms
from voronav.maps import corridor, random_obstacles
from voronav.planning import (
    PlanResult,
    astar_plan,
    build_roadmap,
    clearance_cost,
    rrt_star_plan,
    voronoi_plan,
    weighted_astar_plan,
)
from voronav.planning.grid_search import roadmap_search, search

core = pytest.importorskip("voronav_core")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_plan_parity  # noqa: E402


def _assert_search_equal(passable, **kw):
    ref = search(passable, **kw)
    path, cost, expansions = core.search(passable, **kw)
    assert expansions == ref.expansions
    assert cost == ref.cost  # exact, inf included
    if ref.path is None:
        assert path is None
    else:
        assert path.dtype == ref.path.dtype and np.array_equal(path, ref.path)
    return ref


def _free_pixel(rng, mask):
    pix = np.argwhere(mask)
    y, x = pix[rng.integers(len(pix))]
    return int(y), int(x)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_search_matches_python_exactly(seed):
    """A* and Dijkstra, single and multi source and target, corner_ok, unit
    costs (ties everywhere) and weighted costs (few values, then irrational)."""
    rng = np.random.default_rng(500 + seed)
    h, w = (int(v) for v in rng.integers(2, 70, size=2))
    passable = rng.random((h, w)) < float(rng.choice([0.55, 0.7, 0.9]))
    if passable.sum() < 2:
        pytest.skip("grid too blocked")
    corner_ok = passable | (rng.random((h, w)) < 0.3)
    goal_mask = rng.random((h, w)) < 0.01
    start_mask = rng.random((h, w)) < 0.01
    start_mask[_free_pixel(rng, passable)] = True
    mults = [None, rng.choice([1.0, 1.5, 3.0], size=(h, w)),
             1.0 + 16.0 / rng.uniform(1.0, 9.0, size=(h, w))]
    found = 0
    for mult in mults:
        for _ in range(4):
            s, g = _free_pixel(rng, passable), _free_pixel(rng, passable)
            for kw in (dict(start=s, goal=g), dict(start=s, goal_mask=goal_mask),
                       dict(start_mask=start_mask, goal=g),
                       dict(start_mask=start_mask, goal_mask=goal_mask),
                       dict(start=s, goal=g, corner_ok=corner_ok)):
                ref = _assert_search_equal(passable, cost_mult=mult, **kw)
                found += ref.path is not None
    assert found > 0


def test_search_goal_need_not_be_passable_like_python():
    passable = np.ones((4, 5), dtype=bool)
    passable[2, 3] = False
    ref = _assert_search_equal(passable, start=(0, 0), goal=(2, 3))
    assert ref.path is None and ref.expansions == passable.sum()
    # start on the goal mask: one expansion, zero cost
    goal_mask = np.zeros_like(passable)
    goal_mask[0, 0] = True
    ref = _assert_search_equal(passable, start=(0, 0), goal_mask=goal_mask)
    assert ref.cost == 0.0 and ref.expansions == 1


@pytest.mark.parametrize("kw", [
    dict(),  # neither goal nor goal_mask
    dict(start=(0, 0), goal=(1, 1), goal_mask=np.ones((3, 3), dtype=bool)),
    dict(goal=(1, 1)),  # neither start nor start_mask
    dict(start=(0, 0), start_mask=np.ones((3, 3), dtype=bool), goal=(1, 1)),
    dict(start=(1, 1), goal=(0, 0)),  # start not passable
    dict(start_mask=np.zeros((3, 3), dtype=bool), goal=(0, 0)),
    dict(start=(0, 0), goal=(2, 2), cost_mult=np.full((3, 3), 0.5)),
    dict(start=(0, 0), goal=(2, 2), cost_mult=np.full((3, 3), np.nan)),
    dict(start=(0, 0), goal=(2, 2), cost_mult=np.ones((2, 3))),
])
def test_search_rejects_what_python_rejects(kw):
    passable = np.ones((3, 3), dtype=bool)
    passable[1, 1] = False
    with pytest.raises(ValueError):
        search(passable, **kw)
    with pytest.raises(ValueError):
        core.search(passable, **kw)


def test_search_rejects_out_of_grid_cells_instead_of_wrapping():
    """NumPy would wrap a negative index; the C++ refuses it."""
    passable = np.ones((3, 3), dtype=bool)
    with pytest.raises(ValueError):
        core.search(passable, start=(-1, 0), goal=(2, 2))
    with pytest.raises(ValueError):
        core.search(passable, start=(0, 0), goal=(3, 0))
    with pytest.raises(ValueError):
        core.search(passable, start=(0, 0), goal_mask=np.ones((2, 2), dtype=bool))


# ---------------------------------------------------------------------------
# roadmap_search
# ---------------------------------------------------------------------------


def _assert_layered_equal(safe, skeleton, start, goal, leg, road):
    ref = roadmap_search(safe, skeleton, start, goal, leg, road)
    path, layer, cost, expansions = core.roadmap_search(safe, skeleton, start, goal, leg, road)
    assert expansions == ref.expansions and cost == ref.cost
    if ref.path is None:
        assert path is None and layer is None
    else:
        assert np.array_equal(path, ref.path)
        assert layer.dtype == ref.layer.dtype and np.array_equal(layer, ref.layer)
    return ref


@pytest.mark.parametrize("seed", range(40))
def test_roadmap_search_matches_python_exactly(seed):
    rng = np.random.default_rng(700 + seed)
    h, w = (int(v) for v in rng.integers(3, 60, size=2))
    safe = rng.random((h, w)) < 0.85
    if safe.sum() < 2:
        pytest.skip("grid too blocked")
    # skeleton lines plus noise, partly outside safe (roadmap_search ANDs it)
    skeleton = np.zeros((h, w), dtype=bool)
    skeleton[int(rng.integers(h)), :] = True
    skeleton[:, int(rng.integers(w))] = True
    skeleton |= rng.random((h, w)) < 0.03
    found = 0
    for leg, road in ((np.ones((h, w)), np.ones((h, w))),
                      (rng.choice([1.0, 2.0], size=(h, w)), np.ones((h, w))),
                      (1.0 + 16.0 / rng.uniform(1, 9, (h, w)), 1.0 + 64.0 / rng.uniform(1, 9, (h, w)))):
        for _ in range(4):
            s, g = _free_pixel(rng, safe), _free_pixel(rng, safe)
            found += _assert_layered_equal(safe, skeleton, s, g, leg, road).path is not None
        # endpoints on the skeleton, and start == goal
        on = safe & skeleton
        if on.any():
            p = _free_pixel(rng, on)
            _assert_layered_equal(safe, skeleton, p, _free_pixel(rng, safe), leg, road)
            _assert_layered_equal(safe, skeleton, p, p, leg, road)
        p = _free_pixel(rng, safe)
        _assert_layered_equal(safe, skeleton, p, p, leg, road)
    assert found > 0


def test_roadmap_search_rejects_what_python_rejects():
    safe = np.ones((4, 4), dtype=bool)
    safe[0, 0] = False
    skel = np.zeros((4, 4), dtype=bool)
    ones = np.ones((4, 4))
    bad = ones.copy()
    bad[1, 1] = 0.5
    for args in (((1, 1), (3, 3), bad, ones), ((1, 1), (3, 3), ones, np.ones((3, 4))),
                 ((0, 0), (3, 3), ones, ones), ((1, 1), (0, 0), ones, ones)):
        with pytest.raises(ValueError):
            roadmap_search(safe, skel, *args)
        with pytest.raises(ValueError):
            core.roadmap_search(safe, skel, *args)


# ---------------------------------------------------------------------------
# The planners and the engine switch
# ---------------------------------------------------------------------------


def _assert_plan_equal(py: PlanResult, cpp: PlanResult):
    assert check_plan_parity.differences(py, cpp) == []
    assert isinstance(cpp.expansions, int)
    assert cpp.plan_s >= 0


VARIANTS = [dict(), dict(roadmap_lam=16.0), dict(join_lam=4.0),
            dict(join="best", join_lam=16.0, roadmap_lam=16.0),
            dict(join="best"), dict(join="best", join_lam=64.0)]


def _blobby(rng, size):
    occ = np.zeros((size, size), dtype=bool)
    for _ in range(int(rng.integers(3, 12))):
        y, x = (int(v) for v in rng.integers(0, size, 2))
        dy, dx = (int(v) for v in rng.integers(2, size // 3, 2))
        occ[y : y + dy, x : x + dx] = True
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return occ


@pytest.mark.parametrize("seed", range(12))
def test_planners_match_python_on_random_maps(seed):
    rng = np.random.default_rng(900 + seed)
    occ = _blobby(rng, int(rng.choice([24, 48, 80])))
    rm = build_roadmap(occ, robot_radius=float(rng.choice([1.0, 2.0])), bridge_lam=64.0)
    if rm.safe.sum() < 2:
        pytest.skip("no room")
    for _ in range(6):
        # any two safe pixels, so some queries cross regions and fail
        s, g = _free_pixel(rng, rm.safe), _free_pixel(rng, rm.safe)
        for kw in VARIANTS:
            py = voronoi_plan(rm, s, g, **kw)
            _assert_plan_equal(py, voronoi_plan(rm, s, g, engine="cpp", **kw))
        _assert_plan_equal(astar_plan(rm.safe, s, g), astar_plan(rm.safe, s, g, engine="cpp"))
        for lam in (0.0, 1.0, 64.0):
            _assert_plan_equal(weighted_astar_plan(rm.safe, rm.clearance, s, g, lam),
                               weighted_astar_plan(rm.safe, rm.clearance, s, g, lam, engine="cpp"))


def test_every_voronoi_failure_reason_matches():
    """The three ways voronoi_plan fails, each on both engines."""
    occ = np.zeros((20, 20), dtype=bool)  # open map: no sites, no skeleton
    rm = build_roadmap(occ, robot_radius=0.0)
    assert not rm.skeleton.any()
    for kw in (dict(), dict(join="best")):
        py = voronoi_plan(rm, (2, 2), (17, 17), **kw)
        assert py.info["fail"] == "empty roadmap"
        _assert_plan_equal(py, voronoi_plan(rm, (2, 2), (17, 17), engine="cpp", **kw))
    # cut the corridor: free space and skeleton in two
    rm = build_roadmap(corridor(40, 80, 10), robot_radius=1.0)
    rm.safe[:, 40] = False
    rm.skeleton[:, 40] = False
    reasons = set()
    for start, goal in (((20, 5), (20, 70)), ((20, 70), (20, 5))):
        for kw in (dict(), dict(join="best", join_lam=4.0)):
            py = voronoi_plan(rm, start, goal, **kw)
            reasons.add(py.info.get("fail"))
            _assert_plan_equal(py, voronoi_plan(rm, start, goal, engine="cpp", **kw))
    assert reasons == {"roadmap disconnected", "roadmap unreachable or disconnected"}
    # no skeleton on the start's side
    rm.skeleton[:, :40] = False
    py = voronoi_plan(rm, (20, 5), (20, 70))
    assert py.info["fail"] == "cannot reach roadmap"
    _assert_plan_equal(py, voronoi_plan(rm, (20, 5), (20, 70), engine="cpp"))


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_planners_reject_bad_arguments(engine):
    rm = build_roadmap(two_rooms(60, 100), robot_radius=2.0)
    with pytest.raises(ValueError):
        voronoi_plan(rm, (0, 0), (30, 30), engine=engine)  # start in the wall
    with pytest.raises(ValueError):
        voronoi_plan(rm, (10, 10), (30, 30), join="sideways", engine=engine)
    with pytest.raises(ValueError):
        astar_plan(rm.safe, (10, 10), (-1, 30), engine=engine)
    with pytest.raises(ValueError):
        weighted_astar_plan(rm.safe, rm.clearance, (10, 10), (30, 30), -1.0, engine=engine)
    with pytest.raises(ValueError, match="engine"):
        astar_plan(rm.safe, (10, 10), (30, 30), engine="rust")


def test_engine_accepts_numpy_ints_and_non_contiguous_roadmaps():
    rm = build_roadmap(random_obstacles(64, 64, 10, seed=1), robot_radius=2.0)
    s, g = map(tuple, np.argwhere(rm.safe)[[0, -1]])  # numpy int64 coordinates
    _assert_plan_equal(astar_plan(rm.safe, s, g), astar_plan(rm.safe, s, g, engine="cpp"))
    safe_f = np.asfortranarray(rm.safe)
    clr_f = np.asfortranarray(rm.clearance)
    _assert_plan_equal(weighted_astar_plan(rm.safe, rm.clearance, s, g, 8.0),
                       weighted_astar_plan(safe_f, clr_f, s, g, 8.0, engine="cpp"))


def test_clearance_cost_matches_python():
    clearance = np.array([[0.0, 0.5, 1.0], [2.0, np.inf, 3.7]])
    for lam in (0.0, 1.0, 16.0):
        assert np.array_equal(core.clearance_cost(clearance, lam), clearance_cost(clearance, lam))
    with pytest.raises(ValueError):
        core.clearance_cost(clearance, -1.0)


def test_rrt_star_has_no_engine():
    """RRT* stays in Python: no engine switch to silently ignore."""
    with pytest.raises(TypeError):
        rrt_star_plan(np.ones((8, 8), dtype=bool), (1, 1), (6, 6), engine="cpp")


# ---------------------------------------------------------------------------
# Every query of the quick Q2 benchmark
# ---------------------------------------------------------------------------


def test_every_quick_benchmark_query_matches_python():
    cfg = load_q2_config(ROOT / "configs" / "bench_q2_quick.yaml")
    total = check_plan_parity.Tally()
    for map_i, m in enumerate(expand_all(cfg.q2.maps)):
        tally, bad, info = check_plan_parity.compare_map(cfg, map_i, m)
        assert info["roadmap_identical"], (m.name, info["roadmap_diff"])
        assert bad == [], (m.name, bad[:3])
        total.merge(tally)
    n_variants = len(cfg.q2.voronoi_variants) + 1 + len(cfg.q2.lambdas)
    assert total.runs == 6 * cfg.q2.queries_per_map * n_variants  # 6 maps
    assert total.same_path == total.runs and total.same_expansions == total.runs
    assert total.success_py == total.runs  # one safe region per query: all solvable
