#pragma once

// planning/grid_search.py: the binary heap and the multi-source nearest-source
// field (checkpoint C5), and the searches the planners run (checkpoint C6):
// `search` (A* / multi-target Dijkstra) and `roadmap_search` (the layered A*
// behind voronoi_plan's join="best").
//
// Exact parity: moves, step costs and the heap are ports of the Numba code
// line by line. std::priority_queue would pop equal keys in another order,
// which changes parents and owners. Costs are compared as doubles, so the file
// is compiled with -ffp-contract=off (core/CMakeLists.txt): a fused
// multiply-add rounds differently from Numba's separate operations.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>

#include "voronav/grid.hpp"

namespace voronav {

// Grid neighbors in Numba's order: up, down, left, right, then the diagonals
// (up-left, up-right, down-left, down-right).
inline constexpr std::size_t kMoves = 8;
inline constexpr std::size_t kFirstDiagonal = 4;

struct HeapEntry {
  double key = 0.0;
  int64_t value = 0;
};

// The binary min-heap of grid_search._push / _pop. Equal keys come out in the
// order that exact sequence of sift operations produces, which the tests pin.
class BinaryHeap {
 public:
  void reserve(std::size_t n) { items_.reserve(n); }
  void push(double key, int64_t value);
  // The minimum. Undefined on an empty heap.
  HeapEntry pop() noexcept;
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return items_.size(); }

 private:
  std::vector<HeapEntry> items_;
};

// Every move (u -> v) between pixels owned by different sources, in scan order
// of u then right, down, down-left, down-right.
struct Contacts {
  std::vector<int64_t> u;
  std::vector<int64_t> v;
  std::vector<double> cost;  // source(u) -> u -> v -> source(v)
};

struct SourceField {
  Grid<double> cost;            // +inf where unreached
  std::vector<int64_t> parent;  // flat [H * W]; -1 at sources and unreached pixels
  Grid<int64_t> owner;          // label of the nearest source; 0 if unreached
  Contacts contacts;
};

// grid_search.source_field: one Dijkstra from every pixel with labels > 0 on a
// passable pixel, with search's move rules (corner_ok = passable). With
// cost_mult, entering a pixel costs the step length times its multiplier.
// Throws std::invalid_argument on a shape mismatch, or if cost_mult is not
// >= 1 on every passable pixel (NaN included).
SourceField source_field(GridView<const uint8_t> passable, GridView<const int64_t> labels,
                         std::optional<GridView<const double>> cost_mult = std::nullopt);

// A pixel, (row, column) as in NumPy.
struct Cell {
  int y = 0;
  int x = 0;
  friend bool operator==(const Cell&, const Cell&) = default;
};

struct SearchResult {
  std::vector<Cell> path;  // start first; empty when there is no path
  // Path length, or the weighted cost with cost_mult; +inf without a path.
  double cost = std::numeric_limits<double>::infinity();
  int64_t expansions = 0;  // nodes closed
  [[nodiscard]] bool found() const noexcept { return !path.empty(); }
};

// Step-cost multipliers. A grid of them, as the Python takes; or
// planners.clearance_cost(clearance, lam) = 1 + lam / clearance (clearance > 0,
// else +inf) computed per pixel when it is read, which gives the same doubles
// without building an H x W grid for every query; or 1 everywhere (an
// np.ones grid: multiplying by it changes nothing).
struct ClearanceCost {
  GridView<const double> clearance;
  double lam = 0.0;  // >= 0; NaN behaves as in the Python (see search)
};
struct UnitCost {};
using CostMult = std::variant<UnitCost, GridView<const double>, ClearanceCost>;

// What `search` runs from and to. Exactly one of start / start_mask and
// exactly one of goal / goal_mask, as in the Python.
struct SearchQuery {
  std::optional<Cell> start;
  std::optional<GridView<const uint8_t>> start_mask;  // every passable pixel of it, at cost 0
  std::optional<Cell> goal;                           // A* with the octile heuristic
  std::optional<GridView<const uint8_t>> goal_mask;   // Dijkstra to the nearest of its pixels
  std::optional<GridView<const uint8_t>> corner_ok;   // default: passable
  std::optional<CostMult> cost_mult;                  // >= 1 on passable pixels
};

// grid_search.search: 8-connected moves through `passable`, costing 1 or sqrt(2)
// (times cost_mult of the pixel entered); a diagonal needs both corner pixels
// in corner_ok. Same expansions, cost and path as the Numba code, ties
// included. Throws std::invalid_argument where the Python raises ValueError
// (both or neither of a pair, start not passable, empty start_mask, cost_mult
// not >= 1 on passable pixels or of the wrong shape; a ClearanceCost with lam < 0
// throws as clearance_cost does) and, where NumPy would
// raise IndexError or wrap a negative index, for a start or goal outside the
// grid or a mask of the wrong shape.
SearchResult search(GridView<const uint8_t> passable, const SearchQuery& query);

struct LayeredResult {
  std::vector<Cell> path;     // start first; empty when there is no path
  std::vector<int8_t> layer;  // per pixel: 0 entry leg, 1 roadmap, 2 exit leg
  double cost = std::numeric_limits<double>::infinity();
  int64_t expansions = 0;
  [[nodiscard]] bool found() const noexcept { return !path.empty(); }
};

// grid_search.roadmap_search: one A* over (entry leg, roadmap, exit leg) that
// picks where to join and leave the skeleton. Legs cost step * leg_mult and
// never cross the skeleton; roadmap moves cost step * road_mult. Throws
// std::invalid_argument for multipliers of the wrong shape or not >= 1 on
// safe pixels, a start or goal that is not safe (or outside the grid), or a
// skeleton of the wrong shape.
LayeredResult roadmap_search(GridView<const uint8_t> safe, GridView<const uint8_t> skeleton,
                             Cell start, Cell goal, const CostMult& leg_mult,
                             const CostMult& road_mult);

}  // namespace voronav
