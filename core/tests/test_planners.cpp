// Grid search and planner tests (checkpoint C6): move and cost rules, the
// options of search, roadmap_search's layers, the planners' failure modes,
// invariants on seeded random grids, and exact outputs pinned from
// grid_search.py / planners.py (paths by hash, costs as hex doubles), so this
// file checks Python parity without Python. tests/test_cpp_planner_parity.py
// is the rest.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "voronav/grid.hpp"
#include "voronav/grid_search.hpp"
#include "voronav/planners.hpp"
#include "voronav/roadmap.hpp"

#include "test_random.hpp"

using voronav::Cell;
using voronav::Grid;
using voronav::GridView;
using voronav::Join;
using voronav::LayeredResult;
using voronav::PlanResult;
using voronav::SearchQuery;
using voronav::SearchResult;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// '#' blocked, anything else passable.
Grid<uint8_t> passable_from(const std::vector<std::string>& rows) {
  Grid<uint8_t> g(static_cast<int>(rows.size()), static_cast<int>(rows[0].size()));
  for (int y = 0; y < g.height(); ++y) {
    for (int x = 0; x < g.width(); ++x) {
      g(y, x) = rows[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] == '#' ? 0 : 1;
    }
  }
  return g;
}

// FNV-1a over each path pixel's (y, x) as little-endian int64s, as in the
// Python that produced the pinned values.
uint64_t fnv(const std::vector<Cell>& path) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (const Cell c : path) {
    for (const int v : {c.y, c.x}) {
      const auto bits = static_cast<uint64_t>(static_cast<int64_t>(v));
      for (std::size_t b = 0; b < 8; ++b) {
        h = (h ^ ((bits >> (8U * b)) & 0xFFU)) * 0x100000001b3ULL;
      }
    }
  }
  return h;
}

// map_sources.two_rooms(60, 100), as in test_roadmap.cpp.
Grid<uint8_t> two_rooms_60_100() {
  Grid<uint8_t> g(60, 100, 1);
  const auto fill = [&g](int y0, int y1, int x0, int x1, uint8_t v) {
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        g(y, x) = v;
      }
    }
  };
  fill(3, 57, 3, 48, 0);
  fill(3, 57, 52, 97, 0);
  fill(27, 33, 48, 52, 0);  // door
  fill(10, 22, 15, 30, 1);
  fill(35, 50, 70, 75, 1);
  return g;
}

SearchQuery astar_query(Cell start, Cell goal) {
  SearchQuery q;
  q.start = start;
  q.goal = goal;
  return q;
}

// Every step is one of the 8 moves into `passable`, and diagonals have both
// corners in corner_ok; returns the path's cost summed in path order, which
// is the order the search accumulated it in.
double check_path(GridView<const uint8_t> passable, GridView<const uint8_t> corner_ok,
                  const std::vector<Cell>& path, const GridView<const double>* mult) {
  double cost = 0.0;
  for (std::size_t i = 0; i < path.size(); ++i) {
    const Cell v = path[i];
    EXPECT_NE(passable(v.y, v.x), 0);
    if (i == 0) {
      continue;
    }
    const Cell u = path[i - 1];
    const int dy = std::abs(v.y - u.y);
    const int dx = std::abs(v.x - u.x);
    EXPECT_TRUE(dy <= 1 && dx <= 1 && dy + dx > 0);
    double step = 1.0;
    if (dy + dx == 2) {
      EXPECT_NE(corner_ok(v.y, u.x), 0);
      EXPECT_NE(corner_ok(u.y, v.x), 0);
      step = std::numbers::sqrt2;
    }
    if (mult != nullptr) {
      step = step * (*mult)(v.y, v.x);
    }
    cost = cost + step;
  }
  return cost;
}

Grid<uint8_t> random_passable(std::mt19937_64& rng, int h, int w, double p) {
  Grid<uint8_t> g(h, w);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      g(y, x) = voronav::test::bernoulli(rng, p) ? 1 : 0;
    }
  }
  return g;
}

Cell random_cell_in(std::mt19937_64& rng, const Grid<uint8_t>& mask) {
  for (;;) {
    const Cell c{voronav::test::uniform_int(rng, 0, mask.height() - 1),
                 voronav::test::uniform_int(rng, 0, mask.width() - 1)};
    if (mask(c.y, c.x) != 0) {
      return c;
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// search
// ---------------------------------------------------------------------------

TEST(Search, StraightAndDiagonalCosts) {
  const Grid<uint8_t> open(9, 9, 1);
  const SearchResult line = voronav::search(open.view(), astar_query({4, 0}, {4, 8}));
  EXPECT_EQ(line.cost, 8.0);
  EXPECT_EQ(line.path.size(), 9U);
  EXPECT_EQ(line.expansions, 9);  // the heuristic is exact on a straight line
  const SearchResult diag = voronav::search(open.view(), astar_query({0, 0}, {5, 5}));
  double expected = 0.0;
  for (int i = 0; i < 5; ++i) {
    expected = expected + std::numbers::sqrt2;
  }
  EXPECT_EQ(diag.cost, expected);
}

TEST(Search, EqualCostTiesBreakAsInPython) {
  // Pinned from grid_search.search: an open grid has many shortest paths,
  // and which one comes out depends on the heap's exact tie order.
  const Grid<uint8_t> open(9, 9, 1);
  const SearchResult a = voronav::search(open.view(), astar_query({0, 0}, {8, 4}));
  const std::vector<Cell> want{{0, 0}, {1, 0}, {2, 0}, {3, 1}, {4, 2},
                               {5, 2}, {6, 3}, {7, 3}, {8, 4}};
  EXPECT_EQ(a.path, want);
  EXPECT_EQ(a.expansions, 19);
  EXPECT_EQ(a.cost, 9.65685424949238);

  Grid<uint8_t> bottom(9, 9);
  for (int x = 0; x < 9; ++x) {
    bottom(8, x) = 1;
  }
  SearchQuery q;
  q.start = Cell{4, 4};
  q.goal_mask = bottom.view();
  const SearchResult d = voronav::search(open.view(), q);
  const std::vector<Cell> down{{4, 4}, {5, 4}, {6, 4}, {7, 4}, {8, 4}};
  EXPECT_EQ(d.path, down);
  EXPECT_EQ(d.expansions, 47);
  EXPECT_EQ(d.cost, 4.0);
}

TEST(Search, DiagonalsCannotCutCorners) {
  const auto p = passable_from({
      "..",
      "#.",
  });
  // (1, 1) from (0, 0): the diagonal would cut the blocked corner (1, 0)
  const SearchResult r = voronav::search(p.view(), astar_query({0, 0}, {1, 1}));
  const std::vector<Cell> want{{0, 0}, {0, 1}, {1, 1}};
  EXPECT_EQ(r.path, want);
  EXPECT_EQ(r.cost, 2.0);
}

TEST(Search, CornerOkIsCheckedInsteadOfPassable) {
  // A diagonal skeleton line: passable only along it, corners in free space.
  Grid<uint8_t> line(4, 4);
  for (int i = 0; i < 4; ++i) {
    line(i, i) = 1;
  }
  const Grid<uint8_t> free_space(4, 4, 1);
  SearchQuery q = astar_query({0, 0}, {3, 3});
  EXPECT_FALSE(voronav::search(line.view(), q).found());  // corner_ok = passable
  q.corner_ok = free_space.view();
  const SearchResult r = voronav::search(line.view(), q);
  ASSERT_TRUE(r.found());
  EXPECT_EQ(r.path.size(), 4U);
}

TEST(Search, UnreachableGoalExpandsTheWholeRegion) {
  const auto p = passable_from({
      "...#.",
      "...#.",
      "...#.",
  });
  const SearchResult r = voronav::search(p.view(), astar_query({0, 0}, {1, 4}));
  EXPECT_FALSE(r.found());
  EXPECT_EQ(r.cost, kInf);
  EXPECT_EQ(r.expansions, 9);
}

TEST(Search, GoalNeedNotBePassable) {
  const Grid<uint8_t> p = passable_from({"..#"});
  const SearchResult r = voronav::search(p.view(), astar_query({0, 0}, {0, 2}));
  EXPECT_FALSE(r.found());
  EXPECT_EQ(r.expansions, 2);
}

TEST(Search, GoalMaskFindsTheNearestTarget) {
  const Grid<uint8_t> open(5, 9, 1);
  Grid<uint8_t> targets(5, 9);
  targets(2, 0) = 1;
  targets(2, 7) = 1;
  SearchQuery q;
  q.start = Cell{2, 5};
  q.goal_mask = targets.view();
  const SearchResult r = voronav::search(open.view(), q);
  ASSERT_TRUE(r.found());
  EXPECT_EQ(r.path.back(), (Cell{2, 7}));
  EXPECT_EQ(r.cost, 2.0);
  // starting on a target: zero cost, one expansion
  q.start = Cell{2, 0};
  const SearchResult here = voronav::search(open.view(), q);
  EXPECT_EQ(here.path, (std::vector<Cell>{Cell{2, 0}}));
  EXPECT_EQ(here.cost, 0.0);
  EXPECT_EQ(here.expansions, 1);
}

TEST(Search, StartMaskStartsEverywhereAtOnce) {
  const Grid<uint8_t> open(3, 10, 1);
  Grid<uint8_t> starts(3, 10);
  starts(1, 0) = 1;
  starts(1, 8) = 1;
  starts(0, 9) = 1;
  SearchQuery q;
  q.start_mask = starts.view();
  q.goal = Cell{1, 6};
  const SearchResult r = voronav::search(open.view(), q);
  ASSERT_TRUE(r.found());
  EXPECT_EQ(r.path.front(), (Cell{1, 8}));
  EXPECT_EQ(r.cost, 2.0);
}

TEST(Search, MultiplierCostsThePixelEntered) {
  const Grid<uint8_t> open(1, 4, 1);
  Grid<double> mult(1, 4, 1.0);
  mult(0, 0) = 100.0;  // the start: never entered
  mult(0, 2) = 3.0;
  SearchQuery q = astar_query({0, 0}, {0, 3});
  q.cost_mult = mult.view();
  EXPECT_EQ(voronav::search(open.view(), q).cost, 1.0 + 3.0 + 1.0);
}

TEST(Search, RejectsWhatPythonRejects) {
  Grid<uint8_t> p(3, 3, 1);
  p(1, 1) = 0;
  const Grid<uint8_t> wrong_shape(2, 3, 1);
  const Grid<uint8_t> none(3, 3);
  const auto expect_throw = [&p](const SearchQuery& bad) {
    EXPECT_THROW(static_cast<void>(voronav::search(p.view(), bad)), std::invalid_argument);
  };
  SearchQuery q;
  q.start = Cell{0, 0};
  expect_throw(q);  // neither goal nor goal_mask
  q.goal = Cell{2, 2};
  q.goal_mask = none.view();
  expect_throw(q);  // both
  q.goal_mask.reset();
  q.start_mask = none.view();
  expect_throw(q);  // both start and start_mask
  q.start.reset();
  expect_throw(q);  // start_mask without a passable pixel
  q.start_mask.reset();
  q.start = Cell{1, 1};
  expect_throw(q);  // start not passable
  q.start = Cell{-1, 0};
  expect_throw(q);  // outside: NumPy would wrap this one
  q.start = Cell{0, 0};
  q.goal = Cell{3, 0};
  expect_throw(q);  // goal outside
  q.goal = Cell{2, 2};
  q.corner_ok = wrong_shape.view();
  expect_throw(q);
  q.corner_ok.reset();
  Grid<double> mult(3, 3, 1.0);
  mult(0, 1) = 0.5;
  q.cost_mult = mult.view();
  expect_throw(q);  // < 1 on a passable pixel
  mult(0, 1) = std::numeric_limits<double>::quiet_NaN();
  expect_throw(q);  // NaN too
  mult(0, 1) = 1.0;
  mult(1, 1) = 0.0;  // only passable pixels are checked
  EXPECT_NO_THROW(static_cast<void>(voronav::search(p.view(), q)));
}

TEST(Search, RandomGridPathsAreValidAndOptimal) {
  std::mt19937_64 rng(20261124);
  int found = 0;
  for (int trial = 0; trial < 300; ++trial) {
    const int h = voronav::test::uniform_int(rng, 2, 40);
    const int w = voronav::test::uniform_int(rng, 2, 40);
    const Grid<uint8_t> p = random_passable(rng, h, w, 0.75);
    int n_free = 0;
    const GridView<const uint8_t> cells = p.view();
    for (const uint8_t c : cells.flat()) {
      n_free += c;
    }
    if (n_free < 2) {
      continue;
    }
    Grid<double> mult(h, w);
    const GridView<double> mult_cells = mult.view();
    for (double& m : mult_cells.flat()) {
      m = 1.0 + 8.0 * static_cast<double>(voronav::test::uniform_int(rng, 0, 1000)) / 1000.0;
    }
    const Cell s = random_cell_in(rng, p);
    const Cell g = random_cell_in(rng, p);
    for (const bool weighted : {false, true}) {
      SearchQuery astar = astar_query(s, g);
      SearchQuery dijkstra;
      dijkstra.start = s;
      Grid<uint8_t> target(h, w);
      target(g.y, g.x) = 1;
      dijkstra.goal_mask = target.view();
      if (weighted) {
        astar.cost_mult = mult.view();
        dijkstra.cost_mult = mult.view();
      }
      const SearchResult a = voronav::search(p.view(), astar);
      const SearchResult d = voronav::search(p.view(), dijkstra);
      ASSERT_EQ(a.found(), d.found()) << trial;
      if (!a.found()) {
        continue;
      }
      ++found;
      const GridView<const double> mv = mult.view();
      EXPECT_EQ(check_path(p.view(), p.view(), a.path, weighted ? &mv : nullptr), a.cost);
      EXPECT_EQ(a.path.front(), s);
      EXPECT_EQ(a.path.back(), g);
      // the octile heuristic is consistent, so A* is optimal: same cost as
      // Dijkstra up to summation order
      EXPECT_NEAR(a.cost, d.cost, 1e-9 * (1.0 + d.cost)) << trial;
    }
  }
  EXPECT_GT(found, 300);
}

// ---------------------------------------------------------------------------
// roadmap_search
// ---------------------------------------------------------------------------

TEST(RoadmapSearch, LegsJoinAndLeaveTheRoadmapOnce) {
  // A corridor with its centerline as the skeleton.
  const Grid<uint8_t> safe(7, 20, 1);
  Grid<uint8_t> skel(7, 20);
  for (int x = 0; x < 20; ++x) {
    skel(3, x) = 1;
  }
  const Grid<double> ones(7, 20, 1.0);
  const LayeredResult r =
      voronav::roadmap_search(safe.view(), skel.view(), {0, 1}, {6, 18}, ones.view(), ones.view());
  ASSERT_TRUE(r.found());
  ASSERT_EQ(r.layer.size(), r.path.size());
  EXPECT_EQ(r.layer.front(), 0);
  EXPECT_EQ(r.layer.back(), 2);
  for (std::size_t i = 1; i < r.layer.size(); ++i) {
    EXPECT_GE(r.layer[i], r.layer[i - 1]);
    EXPECT_EQ(skel(r.path[i].y, r.path[i].x) != 0, r.layer[i] == 1) << i;
  }
  EXPECT_EQ(check_path(safe.view(), safe.view(), r.path, nullptr), r.cost);
}

TEST(RoadmapSearch, EndpointsOnTheSkeletonStayOnIt) {
  const Grid<uint8_t> safe(5, 9, 1);
  Grid<uint8_t> skel(5, 9);
  for (int x = 0; x < 9; ++x) {
    skel(2, x) = 1;
  }
  const Grid<double> ones(5, 9, 1.0);
  const LayeredResult r =
      voronav::roadmap_search(safe.view(), skel.view(), {2, 0}, {2, 8}, ones.view(), ones.view());
  ASSERT_TRUE(r.found());
  EXPECT_EQ(r.cost, 8.0);
  for (const int8_t layer : r.layer) {
    EXPECT_EQ(layer, 1);
  }
  const LayeredResult same =
      voronav::roadmap_search(safe.view(), skel.view(), {2, 4}, {2, 4}, ones.view(), ones.view());
  EXPECT_EQ(same.path, (std::vector<Cell>{Cell{2, 4}}));
  EXPECT_EQ(same.expansions, 1);
}

TEST(RoadmapSearch, NoRoadmapMeansNoPath) {
  const Grid<uint8_t> safe(5, 5, 1);
  const Grid<uint8_t> skel(5, 5);
  const Grid<double> ones(5, 5, 1.0);
  const LayeredResult r =
      voronav::roadmap_search(safe.view(), skel.view(), {0, 0}, {4, 4}, ones.view(), ones.view());
  EXPECT_FALSE(r.found());
  EXPECT_TRUE(r.layer.empty());
  EXPECT_EQ(r.cost, kInf);
}

TEST(RoadmapSearch, RejectsBadArguments) {
  Grid<uint8_t> safe(4, 4, 1);
  safe(0, 0) = 0;
  const Grid<uint8_t> skel(4, 4);
  const Grid<double> ones(4, 4, 1.0);
  Grid<double> low(4, 4, 1.0);
  low(2, 2) = 0.5;
  const Grid<double> small(3, 4, 1.0);
  const auto run = [&](Cell s, Cell g, const Grid<double>& leg, const Grid<double>& road) {
    return voronav::roadmap_search(safe.view(), skel.view(), s, g, leg.view(), road.view());
  };
  EXPECT_THROW(static_cast<void>(run({1, 1}, {3, 3}, low, ones)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(run({1, 1}, {3, 3}, ones, small)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(run({0, 0}, {3, 3}, ones, ones)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(run({1, 1}, {4, 3}, ones, ones)), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Planners
// ---------------------------------------------------------------------------

TEST(ClearanceCost, OnePlusLambdaOverClearance) {
  Grid<double> clr(1, 4);
  clr(0, 0) = 0.0;
  clr(0, 1) = 2.0;
  clr(0, 2) = kInf;
  clr(0, 3) = 4.0;
  const Grid<double> c = voronav::clearance_cost(clr.view(), 8.0);
  EXPECT_EQ(c(0, 0), kInf);
  EXPECT_EQ(c(0, 1), 5.0);
  EXPECT_EQ(c(0, 2), 1.0);
  EXPECT_EQ(c(0, 3), 3.0);
  EXPECT_THROW(static_cast<void>(voronav::clearance_cost(clr.view(), -1.0)), std::invalid_argument);
}

TEST(Planners, MatchPythonOnTwoRooms) {
  // Pinned from planners.py on map_sources.two_rooms(60, 100), robot radius 2,
  // bridge_lam 64, jfa+2 (the roadmap itself is pinned in test_roadmap.cpp).
  voronav::RoadmapParams params;
  params.robot_radius = 2.0;
  params.bridge_lam = 64.0;
  const voronav::Roadmap road = voronav::build_roadmap(two_rooms_60_100().view(), params);
  const voronav::RoadmapView rm = voronav::view_of(road);
  const Cell s{4, 37};
  const Cell g{55, 88};
  struct Want {
    Join join;
    double join_lam;
    double roadmap_lam;
    int64_t expansions;
    std::size_t length;
    uint64_t hash;
    int64_t entry_px;
    int64_t exit_px;
  };
  const std::vector<Want> wants{
      {Join::Nearest, 0.0, 0.0, 302, 97, 0x240129530650c425ULL, 3, 3},
      {Join::Nearest, 0.0, 16.0, 610, 105, 0x84613653024c2adeULL, 3, 3},
      {Join::Best, 16.0, 16.0, 3496, 105, 0x05d1416b93850db9ULL, 6, 8},
      {Join::Best, 0.0, 0.0, 1112, 89, 0x56ce09b42d86ba0aULL, 37, 22},
  };
  for (const Want& want : wants) {
    const PlanResult r =
        voronav::voronoi_plan(rm, s, g, {want.join, want.join_lam, want.roadmap_lam});
    const std::string what = std::to_string(static_cast<int>(want.join)) + " " +
                             std::to_string(want.join_lam) + " " + std::to_string(want.roadmap_lam);
    EXPECT_TRUE(r.success()) << what;
    EXPECT_TRUE(r.fail.empty()) << what;
    EXPECT_EQ(r.expansions, want.expansions) << what;
    EXPECT_EQ(r.path.size(), want.length) << what;
    EXPECT_EQ(fnv(r.path), want.hash) << what;
    EXPECT_EQ(r.entry_px, want.entry_px) << what;
    EXPECT_EQ(r.exit_px, want.exit_px) << what;
  }
  const PlanResult a = voronav::astar_plan(rm.safe, s, g);
  EXPECT_EQ(a.expansions, 647);
  EXPECT_EQ(a.path.size(), 72U);
  EXPECT_EQ(fnv(a.path), 0x7b2d82a1823a05f3ULL);
  const PlanResult wa = voronav::weighted_astar_plan(rm.safe, rm.clearance, s, g, 8.0);
  EXPECT_EQ(wa.expansions, 3742);
  EXPECT_EQ(wa.path.size(), 85U);
  EXPECT_EQ(fnv(wa.path), 0x2bc1a811ed4073c9ULL);
  EXPECT_EQ(wa.weighted_cost, 0x1.a00184572a795p+7);
}

TEST(Planners, VoronoiFailureReasons) {
  // A corridor cut in two at x = 10, with a centerline skeleton.
  Grid<uint8_t> safe(5, 21, 1);
  Grid<uint8_t> skel(5, 21);
  for (int x = 0; x < 21; ++x) {
    skel(2, x) = 1;
  }
  for (int y = 0; y < 5; ++y) {
    safe(y, 10) = 0;
    skel(y, 10) = 0;
  }
  const Grid<double> clr(5, 21, 3.0);
  voronav::RoadmapView rm{safe.view(), skel.view(), clr.view()};
  const auto reason = [&rm](Join join) {
    return voronav::voronoi_plan(rm, {0, 1}, {4, 19}, {join, 4.0, 0.0}).fail;
  };
  EXPECT_EQ(reason(Join::Nearest), "roadmap disconnected");
  EXPECT_EQ(reason(Join::Best), "roadmap unreachable or disconnected");
  for (int x = 0; x < 10; ++x) {
    skel(2, x) = 0;
  }
  EXPECT_EQ(reason(Join::Nearest), "cannot reach roadmap");
  const Grid<uint8_t> empty(5, 21);
  rm.skeleton = empty.view();
  EXPECT_EQ(reason(Join::Nearest), "empty roadmap");
  EXPECT_EQ(reason(Join::Best), "empty roadmap");
  const PlanResult r = voronav::voronoi_plan(rm, {0, 1}, {4, 19});
  EXPECT_FALSE(r.success());
  EXPECT_EQ(r.expansions, 0);
}

TEST(Planners, RejectEndpointsOutsideSafeSpace) {
  Grid<uint8_t> safe(5, 5, 1);
  safe(2, 2) = 0;
  const Grid<double> clr(5, 5, 2.0);
  const Grid<uint8_t> skel(5, 5, 1);
  const voronav::RoadmapView rm{safe.view(), skel.view(), clr.view()};
  for (const Cell bad : {Cell{2, 2}, Cell{-1, 0}, Cell{0, 5}}) {
    EXPECT_THROW(static_cast<void>(voronav::astar_plan(safe.view(), bad, {0, 0})),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(voronav::astar_plan(safe.view(), {0, 0}, bad)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(voronav::voronoi_plan(rm, bad, {0, 0})), std::invalid_argument);
    EXPECT_THROW(
        static_cast<void>(voronav::weighted_astar_plan(safe.view(), clr.view(), {0, 0}, bad, 1.0)),
        std::invalid_argument);
  }
  EXPECT_THROW(static_cast<void>(
                   voronav::weighted_astar_plan(safe.view(), clr.view(), {0, 0}, {4, 4}, -1.0)),
               std::invalid_argument);
  const Grid<uint8_t> small(4, 5, 1);
  const voronav::RoadmapView mismatched{safe.view(), small.view(), clr.view()};
  EXPECT_THROW(static_cast<void>(voronav::voronoi_plan(mismatched, {0, 0}, {4, 4})),
               std::invalid_argument);
}

TEST(Planners, WeightedAtLambdaZeroIsPlainAStar) {
  std::mt19937_64 rng(7);
  for (int trial = 0; trial < 50; ++trial) {
    const Grid<uint8_t> p = random_passable(rng, 30, 30, 0.8);
    Grid<double> clr(30, 30);
    const GridView<double> clr_cells = clr.view();
    for (double& c : clr_cells.flat()) {
      c = 1.0 + static_cast<double>(voronav::test::uniform_int(rng, 0, 9));
    }
    const Cell s = random_cell_in(rng, p);
    const Cell g = random_cell_in(rng, p);
    const PlanResult a = voronav::astar_plan(p.view(), s, g);
    const PlanResult w = voronav::weighted_astar_plan(p.view(), clr.view(), s, g, 0.0);
    EXPECT_EQ(a.path, w.path) << trial;
    EXPECT_EQ(a.expansions, w.expansions) << trial;
  }
}
