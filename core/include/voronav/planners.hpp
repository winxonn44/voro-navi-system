#pragma once

// The grid planners of planning/planners.py (checkpoint C6): voronoi_plan (both
// join modes), astar_plan and weighted_astar_plan. They return what the Python
// returns, apart from timing: the same success or failure, expansions, path
// (pixel for pixel, ties included) and info fields
// (tests/test_cpp_planner_parity.py). RRT*, smoothing and the metrics stay in
// Python.
//
// Costs are compared exactly, so planners.cpp is compiled with
// -ffp-contract=off, like grid_search.cpp.

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "voronav/grid.hpp"
#include "voronav/grid_search.hpp"
#include "voronav/roadmap.hpp"

namespace voronav {

enum class Join : std::uint8_t { Nearest, Best };

// voronoi_plan's options; the defaults are the original planner. A lambda
// that is not > 0 (0, negative or NaN) means unweighted, as in the Python.
struct VoronoiParams {
  Join join = Join::Nearest;
  double join_lam = 0.0;     // legs cost 1 + join_lam / clearance per unit length
  double roadmap_lam = 0.0;  // roadmap moves the same, with roadmap_lam
};

struct PlanResult {
  std::vector<Cell> path;  // start first; empty on failure
  double plan_s = 0.0;     // query time, endpoint checks excluded as in the Python
  int64_t expansions = 0;
  std::string fail;      // voronoi_plan: info["fail"]; empty on success
  int64_t entry_px = 0;  // voronoi_plan on success: info["entry_px"]
  int64_t exit_px = 0;   // and info["exit_px"]
  double weighted_cost = std::numeric_limits<double>::infinity();  // weighted_astar_plan
  [[nodiscard]] bool success() const noexcept { return !path.empty(); }
};

// What voronoi_plan reads from a roadmap: views, so a Python Roadmap can be
// planned on without a copy.
struct RoadmapView {
  GridView<const uint8_t> safe;
  GridView<const uint8_t> skeleton;
  GridView<const double> clearance;
};

[[nodiscard]] RoadmapView view_of(const Roadmap& rm) noexcept;

// planners.clearance_cost: 1 + lam / clearance where clearance > 0, +inf
// elsewhere (1 where clearance is +inf). Throws std::invalid_argument if lam < 0.
Grid<double> clearance_cost(GridView<const double> clearance, double lam);

// planners.voronoi_plan. Throws std::invalid_argument if start or goal is not
// in safe free space or the three grids differ in shape.
PlanResult voronoi_plan(const RoadmapView& rm, Cell start, Cell goal,
                        const VoronoiParams& params = {});

// planners.astar_plan: shortest 8-connected path through `safe`.
PlanResult astar_plan(GridView<const uint8_t> safe, Cell start, Cell goal);

// planners.weighted_astar_plan: A* with step cost * (1 + lam / clearance of the
// pixel entered), computed per pixel as it is read. weighted_cost
// is the search's cost (+inf on failure).
PlanResult weighted_astar_plan(GridView<const uint8_t> safe, GridView<const double> clearance,
                               Cell start, Cell goal, double lam);

}  // namespace voronav
