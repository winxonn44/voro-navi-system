#include "voronav/grid_search.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace voronav {

namespace {

constexpr std::array<int, kMoves> kDy{-1, 1, 0, 0, -1, -1, 1, 1};
constexpr std::array<int, kMoves> kDx{0, 0, -1, 1, -1, 1, -1, 1};
// right, down, down-left, down-right: covers each unordered neighbor pair once
constexpr std::array<std::size_t, 4> kContactMoves{3, 1, 6, 7};
constexpr double kInf = std::numeric_limits<double>::infinity();

// grid_search._octile, in the same operations: integer |dy| + |dx|, then a
// double; fp-contract is off, so the multiply and add round separately.
double octile(int y, int x, int gy, int gx) noexcept {
  const int dy = y > gy ? y - gy : gy - y;
  const int dx = x > gx ? x - gx : gx - x;
  return static_cast<double>(dy + dx) +
         (std::numbers::sqrt2 - 2.0) * static_cast<double>(std::min(dy, dx));
}

template <typename T>
void require_shape(GridView<T> a, int h, int w, const std::string& what) {
  if (a.height != h || a.width != w) {
    throw std::invalid_argument(what + " must have the grid's shape");
  }
}

bool in_grid(Cell c, int h, int w) noexcept { return c.y >= 0 && c.y < h && c.x >= 0 && c.x < w; }

std::string cell_str(Cell c) {
  return "(" + std::to_string(c.y) + ", " + std::to_string(c.x) + ")";
}

// The Python's `(mult[passable] >= 1.0).all()`: NaN fails it too.
bool at_least_one_on(GridView<const uint8_t> passable, GridView<const double> mult) noexcept {
  const auto p = passable.flat();
  const auto m = mult.flat();
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (p[i] != 0 && !(m[i] >= 1.0)) {
      return false;
    }
  }
  return true;
}

// The parent chain from `found` back to a node with no parent, start first.
// States are flat pixels plus layer * n; layer_of receives each state's layer.
template <typename ParentVec, typename OnState>
std::vector<Cell> trace_back(const ParentVec& parent, int64_t found, int64_t n, int width,
                             OnState on_state) {
  std::vector<int64_t> states;
  for (int64_t u = found; u >= 0; u = parent[static_cast<std::size_t>(u)]) {
    states.push_back(u);
  }
  std::reverse(states.begin(), states.end());
  std::vector<Cell> path;
  path.reserve(states.size());
  for (const int64_t s : states) {
    const int64_t p = s % n;
    on_state(s / n);
    path.push_back({static_cast<int>(p / width), static_cast<int>(p % width)});
  }
  return path;
}

// grid_search._leg_cell: the pixels a leg can reach from `goal` without
// stepping onto or diagonally across the skeleton. Empty if goal is on it.
std::vector<uint8_t> leg_cell(GridView<const uint8_t> safe, const std::vector<uint8_t>& skel,
                              Cell goal) {
  const int h = safe.height;
  const int w = safe.width;
  const auto at = [w](int y, int x) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
  };
  std::vector<uint8_t> cell(safe.size(), 0);
  if (skel[at(goal.y, goal.x)] != 0) {
    return cell;
  }
  std::vector<Cell> stack{goal};
  cell[at(goal.y, goal.x)] = 1;
  while (!stack.empty()) {
    const Cell u = stack.back();
    stack.pop_back();
    for (std::size_t i = 0; i < kMoves; ++i) {
      const int vy = u.y + kDy[i];
      const int vx = u.x + kDx[i];
      if (vy < 0 || vy >= h || vx < 0 || vx >= w || safe(vy, vx) == 0) {
        continue;
      }
      if (skel[at(vy, vx)] != 0 || cell[at(vy, vx)] != 0) {
        continue;
      }
      if (i >= kFirstDiagonal && (safe(vy, u.x) == 0 || safe(u.y, vx) == 0)) {
        continue;
      }
      if (i >= kFirstDiagonal && skel[at(vy, u.x)] != 0 && skel[at(u.y, vx)] != 0) {
        continue;
      }
      cell[at(vy, vx)] = 1;
      stack.push_back({vy, vx});
    }
  }
  return cell;
}

// Per-pixel multipliers for each CostMult alternative. NoMult is the Python's
// unweighted branch, which does not multiply at all.
struct NoMult {};
struct UnitMult {
  double operator()(int /*y*/, int /*x*/) const noexcept { return 1.0; }
};
struct GridMult {
  GridView<const double> m;
  double operator()(int y, int x) const noexcept { return m(y, x); }
};
// planners.clearance_cost, one pixel at a time: the same expression, so the
// same double.
struct ClearanceMult {
  GridView<const double> c;
  double lam = 0.0;
  double operator()(int y, int x) const noexcept {
    const double v = c(y, x);
    return v > 0 ? 1.0 + lam / v : kInf;
  }
};

enum class MultCheck : std::uint8_t { kOk, kShape, kValues };

// The Python's checks on a multiplier grid (its shape, then >= 1 on every
// pixel of `passable`), applied to a CostMult. A ClearanceCost throws for
// lam < 0, as clearance_cost does before the search is called. With a finite
// lam >= 0 every value is >= 1 (or +inf), so only a non-finite lam is scanned.
MultCheck check_mult(const CostMult& mult, GridView<const uint8_t> passable) {
  const int h = passable.height;
  const int w = passable.width;
  if (const auto* grid = std::get_if<GridView<const double>>(&mult)) {
    if (grid->height != h || grid->width != w) {
      return MultCheck::kShape;
    }
    return at_least_one_on(passable, *grid) ? MultCheck::kOk : MultCheck::kValues;
  }
  if (const auto* cc = std::get_if<ClearanceCost>(&mult)) {
    if (cc->lam < 0) {
      throw std::invalid_argument("lam must be >= 0");
    }
    if (cc->clearance.height != h || cc->clearance.width != w) {
      return MultCheck::kShape;
    }
    if (!std::isfinite(cc->lam)) {
      const ClearanceMult f{cc->clearance, cc->lam};
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          if (passable(y, x) != 0 && !(f(y, x) >= 1.0)) {
            return MultCheck::kValues;
          }
        }
      }
    }
  }
  return MultCheck::kOk;
}

// Calls fn with the functor for `mult`.
template <typename Fn>
auto visit_mult(const CostMult& mult, Fn&& fn) {
  return std::visit(
      [fn = std::forward<Fn>(fn)](const auto& m) {
        using M = std::decay_t<decltype(m)>;
        if constexpr (std::is_same_v<M, UnitCost>) {
          return fn(UnitMult{});
        } else if constexpr (std::is_same_v<M, ClearanceCost>) {
          return fn(ClearanceMult{m.clearance, m.lam});
        } else {
          return fn(GridMult{m});
        }
      },
      mult);
}

// Node states. A node's g and parent are written when it is first reached
// and read only after, so they are allocated without being filled: an
// unreached node's g is +inf by its state. This replaces the Python's
// O(H * W) np.full per search and changes no result.
constexpr uint8_t kUnseen = 0;
constexpr uint8_t kOpen = 1;
constexpr uint8_t kClosed = 2;
using Costs = std::vector<double, DefaultInitAllocator<double>>;
using Parents = std::vector<int64_t, DefaultInitAllocator<int64_t>>;

struct Goal {
  bool use_h = false;
  Cell cell;                     // with use_h
  int64_t flat = -1;             // with use_h
  GridView<const uint8_t> mask;  // without
};

// grid_search._search, line by line, for one multiplier type.
template <typename Mult>
SearchResult run_search(GridView<const uint8_t> passable, GridView<const uint8_t> corner_ok,
                        const std::vector<int64_t>& starts, const Goal& goal, const Mult& mult) {
  const int h = passable.height;
  const int w = passable.width;
  const auto width = static_cast<int64_t>(w);
  const std::size_t n = passable.size();
  Costs g(n);
  Parents parent(n);
  std::vector<uint8_t> state(n, kUnseen);
  BinaryHeap heap;
  heap.reserve(1024);
  for (const int64_t s : starts) {
    const auto ss = static_cast<std::size_t>(s);
    g[ss] = 0.0;
    parent[ss] = -1;
    state[ss] = kOpen;
    const auto sy = static_cast<int>(s / width);
    const auto sx = static_cast<int>(s % width);
    heap.push(goal.use_h ? octile(sy, sx, goal.cell.y, goal.cell.x) : 0.0, s);
  }
  SearchResult out;
  int64_t found = -1;
  while (!heap.empty()) {
    const int64_t u = heap.pop().value;
    const auto uu = static_cast<std::size_t>(u);
    if (state[uu] == kClosed) {
      continue;  // stale heap entry (lazy deletion)
    }
    state[uu] = kClosed;
    ++out.expansions;
    const auto uy = static_cast<int>(u / width);
    const auto ux = static_cast<int>(u % width);
    if (goal.use_h ? u == goal.flat : goal.mask(uy, ux) != 0) {
      found = u;
      break;
    }
    for (std::size_t i = 0; i < kMoves; ++i) {
      const int vy = uy + kDy[i];
      const int vx = ux + kDx[i];
      if (vy < 0 || vy >= h || vx < 0 || vx >= w || passable(vy, vx) == 0) {
        continue;
      }
      double step = 1.0;
      if (i >= kFirstDiagonal) {
        if (corner_ok(vy, ux) == 0 || corner_ok(uy, vx) == 0) {
          continue;
        }
        step = std::numbers::sqrt2;
      }
      if constexpr (!std::is_same_v<Mult, NoMult>) {
        step = step * mult(vy, vx);
      }
      const std::size_t v = passable.index(vy, vx);
      if (state[v] == kClosed) {
        continue;
      }
      const double cand = g[uu] + step;
      if (cand < (state[v] == kUnseen ? kInf : g[v])) {
        g[v] = cand;
        parent[v] = u;
        state[v] = kOpen;
        const double f = cand + (goal.use_h ? octile(vy, vx, goal.cell.y, goal.cell.x) : 0.0);
        heap.push(f, static_cast<int64_t>(v));
      }
    }
  }
  if (found < 0) {
    return out;
  }
  const auto ff = static_cast<std::size_t>(found);
  out.cost = g[ff];
  out.path = trace_back(parent, found, static_cast<int64_t>(n), w, [](int64_t) {});
  return out;
}

}  // namespace

// Both sifts move a hole instead of swapping: the same comparisons as the
// Numba code's swaps, so the same final array, with half the stores.
void BinaryHeap::push(double key, int64_t value) {
  items_.push_back({key, value});
  std::size_t i = items_.size() - 1;
  while (i > 0) {
    const std::size_t parent = (i - 1) / 2;
    if (items_[parent].key <= key) {
      break;
    }
    items_[i] = items_[parent];
    i = parent;
  }
  items_[i] = {key, value};
}

HeapEntry BinaryHeap::pop() noexcept {
  const HeapEntry top = items_[0];
  const HeapEntry moving = items_.back();
  items_.pop_back();
  const std::size_t last = items_.size();  // the Numba code's size - 1
  std::size_t i = 0;
  for (;;) {
    const std::size_t left = 2 * i + 1;
    if (left >= last) {
      break;
    }
    std::size_t child = left;
    if (left + 1 < last && items_[left + 1].key < items_[left].key) {
      child = left + 1;
    }
    if (moving.key <= items_[child].key) {
      break;
    }
    items_[i] = items_[child];
    i = child;
  }
  if (last > 0) {
    items_[i] = moving;
  }
  return top;
}

SourceField source_field(GridView<const uint8_t> passable, GridView<const int64_t> labels,
                         std::optional<GridView<const double>> cost_mult) {
  const int h = passable.height;
  const int w = passable.width;
  if (labels.height != h || labels.width != w) {
    throw std::invalid_argument("source_field: labels must have the grid's shape");
  }
  const bool use_w = cost_mult.has_value();
  GridView<const double> mult;
  if (use_w) {
    mult = *cost_mult;
    if (mult.height != h || mult.width != w) {
      throw std::invalid_argument("source_field: cost_mult must have the grid's shape");
    }
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        if (passable(y, x) != 0 && !(mult(y, x) >= 1.0)) {
          throw std::invalid_argument("cost_mult must be >= 1 on passable pixels");
        }
      }
    }
  }

  const int64_t width = w;
  SourceField out{Grid<double>(h, w, std::numeric_limits<double>::infinity()),
                  std::vector<int64_t>(passable.size(), -1),
                  Grid<int64_t>(h, w),
                  {}};
  Grid<uint8_t> closed(h, w);
  BinaryHeap heap;
  heap.reserve(1024);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (labels(y, x) > 0 && passable(y, x) != 0) {
        out.cost(y, x) = 0.0;
        out.owner(y, x) = labels(y, x);
        heap.push(0.0, static_cast<int64_t>(passable.index(y, x)));
      }
    }
  }
  while (!heap.empty()) {
    const int64_t u = heap.pop().value;
    const auto uy = static_cast<int>(u / width);
    const auto ux = static_cast<int>(u % width);
    if (closed(uy, ux) != 0) {
      continue;  // stale entry (lazy deletion)
    }
    closed(uy, ux) = 1;
    for (std::size_t i = 0; i < kMoves; ++i) {
      const int vy = uy + kDy[i];
      const int vx = ux + kDx[i];
      if (vy < 0 || vy >= h || vx < 0 || vx >= w || passable(vy, vx) == 0) {
        continue;
      }
      double step = 1.0;
      if (i >= kFirstDiagonal) {
        if (passable(vy, ux) == 0 || passable(uy, vx) == 0) {
          continue;
        }
        step = std::numbers::sqrt2;
      }
      if (use_w) {
        step = step * mult(vy, vx);
      }
      if (closed(vy, vx) != 0) {
        continue;
      }
      const double cand = out.cost(uy, ux) + step;
      if (cand < out.cost(vy, vx)) {
        out.cost(vy, vx) = cand;
        const auto v = static_cast<int64_t>(passable.index(vy, vx));
        out.parent[static_cast<std::size_t>(v)] = u;
        out.owner(vy, vx) = out.owner(uy, ux);
        heap.push(cand, v);
      }
    }
  }

  for (int uy = 0; uy < h; ++uy) {
    for (int ux = 0; ux < w; ++ux) {
      const int64_t owner_u = out.owner(uy, ux);
      if (owner_u == 0) {
        continue;
      }
      for (const std::size_t i : kContactMoves) {
        const int vy = uy + kDy[i];
        const int vx = ux + kDx[i];
        if (vy < 0 || vy >= h || vx < 0 || vx >= w) {
          continue;
        }
        const int64_t owner_v = out.owner(vy, vx);
        if (owner_v == 0 || owner_v == owner_u) {
          continue;
        }
        double step = 1.0;
        if (i >= kFirstDiagonal) {
          if (passable(vy, ux) == 0 || passable(uy, vx) == 0) {
            continue;
          }
          step = std::numbers::sqrt2;
        }
        if (use_w) {
          step = step * 0.5 * (mult(uy, ux) + mult(vy, vx));
        }
        out.contacts.u.push_back(static_cast<int64_t>(passable.index(uy, ux)));
        out.contacts.v.push_back(static_cast<int64_t>(passable.index(vy, vx)));
        out.contacts.cost.push_back(out.cost(uy, ux) + step + out.cost(vy, vx));
      }
    }
  }
  return out;
}

SearchResult search(GridView<const uint8_t> passable, const SearchQuery& query) {
  if (query.goal.has_value() == query.goal_mask.has_value()) {
    throw std::invalid_argument("give exactly one of goal / goal_mask");
  }
  if (query.start.has_value() == query.start_mask.has_value()) {
    throw std::invalid_argument("give exactly one of start / start_mask");
  }
  const int h = passable.height;
  const int w = passable.width;

  std::vector<int64_t> starts;
  if (query.start) {
    const Cell s = *query.start;
    if (!in_grid(s, h, w) || passable(s.y, s.x) == 0) {
      throw std::invalid_argument("start " + cell_str(s) + " is not passable");
    }
    starts.push_back(static_cast<int64_t>(passable.index(s.y, s.x)));
  } else {
    const GridView<const uint8_t> mask = *query.start_mask;
    require_shape(mask, h, w, "start_mask");
    const auto m = mask.flat();
    const auto p = passable.flat();
    for (std::size_t i = 0; i < p.size(); ++i) {
      if (m[i] != 0 && p[i] != 0) {
        starts.push_back(static_cast<int64_t>(i));
      }
    }
    if (starts.empty()) {
      throw std::invalid_argument("start_mask has no passable pixels");
    }
  }
  const GridView<const uint8_t> corner_ok = query.corner_ok.value_or(passable);
  require_shape(corner_ok, h, w, "corner_ok");
  if (query.cost_mult) {
    switch (check_mult(*query.cost_mult, passable)) {
      case MultCheck::kShape:
        throw std::invalid_argument("cost_mult must have the grid's shape");
      case MultCheck::kValues:
        throw std::invalid_argument("cost_mult must be >= 1 on passable pixels");
      case MultCheck::kOk:
        break;
    }
  }
  Goal goal;
  if (query.goal) {
    goal.use_h = true;
    goal.cell = *query.goal;
    if (!in_grid(goal.cell, h, w)) {
      throw std::invalid_argument("goal " + cell_str(goal.cell) + " is outside the grid");
    }
    goal.flat = static_cast<int64_t>(passable.index(goal.cell.y, goal.cell.x));
  } else {
    goal.mask = *query.goal_mask;
    require_shape(goal.mask, h, w, "goal_mask");
  }
  if (!query.cost_mult) {
    return run_search(passable, corner_ok, starts, goal, NoMult{});
  }
  return visit_mult(*query.cost_mult, [&](const auto& mult) {
    return run_search(passable, corner_ok, starts, goal, mult);
  });
}

namespace {

// grid_search._layered, line by line, for one pair of multiplier types.
template <typename LegMult, typename RoadMult>
LayeredResult run_layered(GridView<const uint8_t> safe, const std::vector<uint8_t>& skel,
                          Cell start, Cell goal, const LegMult& leg_mult,
                          const RoadMult& road_mult) {
  const int h = safe.height;
  const int w = safe.width;
  const std::size_t n = safe.size();
  const auto nn = static_cast<int64_t>(n);
  const auto width = static_cast<int64_t>(w);
  const auto at = [w](int y, int x) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
  };
  Costs g(3 * n);
  Parents parent(3 * n);
  std::vector<uint8_t> state(3 * n, kUnseen);
  BinaryHeap heap;
  heap.reserve(1024);
  const auto start_flat = static_cast<int64_t>(at(start.y, start.x));
  const auto goal_flat = static_cast<int64_t>(at(goal.y, goal.x));
  const int64_t s0 = skel[at(start.y, start.x)] == 0 ? start_flat : nn + start_flat;
  const auto ss = static_cast<std::size_t>(s0);
  g[ss] = 0.0;
  parent[ss] = -1;
  state[ss] = kOpen;
  heap.push(octile(start.y, start.x, goal.y, goal.x), s0);
  const int64_t target = skel[at(goal.y, goal.x)] != 0 ? nn + goal_flat : 2 * nn + goal_flat;
  const std::vector<uint8_t> exit_ok = leg_cell(safe, skel, goal);

  LayeredResult out;
  int64_t found = -1;
  while (!heap.empty()) {
    const int64_t u = heap.pop().value;
    const auto uu = static_cast<std::size_t>(u);
    if (state[uu] == kClosed) {
      continue;
    }
    state[uu] = kClosed;
    ++out.expansions;
    if (u == target) {
      found = u;
      break;
    }
    const int64_t layer = u / nn;
    const int64_t p = u % nn;
    const auto uy = static_cast<int>(p / width);
    const auto ux = static_cast<int>(p % width);
    for (std::size_t i = 0; i < kMoves; ++i) {
      const int vy = uy + kDy[i];
      const int vx = ux + kDx[i];
      if (vy < 0 || vy >= h || vx < 0 || vx >= w || safe(vy, vx) == 0) {
        continue;
      }
      const bool on = skel[at(vy, vx)] != 0;
      int64_t nl = 0;
      if (layer == 0) {
        nl = on ? 1 : 0;
      } else if (layer == 1) {
        nl = on ? 1 : 2;
      } else {
        if (on) {
          continue;
        }
        nl = 2;
      }
      if (nl == 2 && exit_ok[at(vy, vx)] == 0) {
        continue;
      }
      double step = 1.0;
      if (i >= kFirstDiagonal) {
        if (safe(vy, ux) == 0 || safe(uy, vx) == 0) {
          continue;
        }
        if (nl != 1 && layer != 1 && skel[at(vy, ux)] != 0 && skel[at(uy, vx)] != 0) {
          continue;  // leg crossing the roadmap diagonally
        }
        step = std::numbers::sqrt2;
      }
      // A leg step costs the multiplier of its pixel nearer the roadmap (the
      // destination on the way in, the source on the way out).
      if (nl == 1) {
        step = step * (layer == 1 ? road_mult(vy, vx) : leg_mult(vy, vx));
      } else if (nl == 0) {
        step = step * leg_mult(vy, vx);
      } else {
        step = step * leg_mult(uy, ux);
      }
      const auto v = static_cast<std::size_t>(nl * nn) + at(vy, vx);
      if (state[v] == kClosed) {
        continue;
      }
      const double cand = g[uu] + step;
      if (cand < (state[v] == kUnseen ? kInf : g[v])) {
        g[v] = cand;
        parent[v] = u;
        state[v] = kOpen;
        heap.push(cand + octile(vy, vx, goal.y, goal.x), static_cast<int64_t>(v));
      }
    }
  }
  if (found < 0) {
    return out;
  }
  out.cost = g[static_cast<std::size_t>(found)];
  out.path = trace_back(parent, found, nn, w,
                        [&out](int64_t layer) { out.layer.push_back(static_cast<int8_t>(layer)); });
  return out;
}

}  // namespace

LayeredResult roadmap_search(GridView<const uint8_t> safe, GridView<const uint8_t> skeleton,
                             Cell start, Cell goal, const CostMult& leg_mult,
                             const CostMult& road_mult) {
  const int h = safe.height;
  const int w = safe.width;
  const auto require_valid = [safe](const CostMult& m, const char* name) {
    if (check_mult(m, safe) != MultCheck::kOk) {
      throw std::invalid_argument(std::string(name) +
                                  " must have the grid's shape and be >= 1 on safe pixels");
    }
  };
  require_valid(leg_mult, "leg_mult");
  require_valid(road_mult, "road_mult");
  if (!in_grid(start, h, w) || !in_grid(goal, h, w) || safe(start.y, start.x) == 0 ||
      safe(goal.y, goal.x) == 0) {
    throw std::invalid_argument("start and goal must be safe");
  }
  require_shape(skeleton, h, w, "skeleton");

  // skel = skeleton & safe
  const std::size_t n = safe.size();
  std::vector<uint8_t> skel(n);
  const auto sk = skeleton.flat();
  const auto sa = safe.flat();
  for (std::size_t i = 0; i < n; ++i) {
    skel[i] = (sk[i] != 0 && sa[i] != 0) ? 1 : 0;
  }
  return visit_mult(leg_mult, [&](const auto& leg) {
    return visit_mult(road_mult, [&](const auto& road) {
      return run_layered(safe, skel, start, goal, leg, road);
    });
  });
}

}  // namespace voronav
