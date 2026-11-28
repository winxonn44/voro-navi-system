#include "voronav/planners.hpp"

#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace voronav {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// planners._check_endpoints, for one endpoint.
void check_endpoint(GridView<const uint8_t> safe, const char* name, Cell p) {
  if (p.y < 0 || p.y >= safe.height || p.x < 0 || p.x >= safe.width || safe(p.y, p.x) == 0) {
    throw std::invalid_argument(std::string(name) + " (" + std::to_string(p.y) + ", " +
                                std::to_string(p.x) + ") is not in safe free space");
  }
}

void check_endpoints(GridView<const uint8_t> safe, Cell start, Cell goal) {
  check_endpoint(safe, "start", start);
  check_endpoint(safe, "goal", goal);
}

bool any(GridView<const uint8_t> mask) noexcept {
  for (const uint8_t cell : mask.flat()) {
    if (cell != 0) {
      return true;
    }
  }
  return false;
}

}  // namespace

RoadmapView view_of(const Roadmap& rm) noexcept {
  return {rm.safe.view(), rm.skeleton.view(), rm.clearance.view()};
}

Grid<double> clearance_cost(GridView<const double> clearance, double lam) {
  if (lam < 0) {
    throw std::invalid_argument("lam must be >= 0");
  }
  Grid<double> out(clearance.height, clearance.width, kUninitialized);
  const auto src = clearance.flat();
  double* dst = out.data();
  for (std::size_t i = 0; i < src.size(); ++i) {
    dst[i] = src[i] > 0 ? 1.0 + lam / src[i] : std::numeric_limits<double>::infinity();
  }
  return out;
}

PlanResult voronoi_plan(const RoadmapView& rm, Cell start, Cell goal, const VoronoiParams& params) {
  const int h = rm.safe.height;
  const int w = rm.safe.width;
  if (rm.skeleton.height != h || rm.skeleton.width != w || rm.clearance.height != h ||
      rm.clearance.width != w) {
    throw std::invalid_argument("voronoi_plan: safe, skeleton and clearance differ in shape");
  }
  check_endpoints(rm.safe, start, goal);
  const auto t0 = Clock::now();
  PlanResult out;
  const auto fail = [&out, t0](const char* reason) {
    out.path.clear();
    out.fail = reason;
    out.plan_s = seconds_since(t0);
    return std::move(out);
  };

  if (!any(rm.skeleton)) {
    return fail("empty roadmap");
  }
  // 1 + lam / clearance, read per pixel (the same doubles as the Python's
  // clearance_cost grid, without building one per query)
  std::optional<CostMult> leg_mult;
  std::optional<CostMult> road_mult;
  if (params.join_lam > 0) {
    leg_mult = ClearanceCost{rm.clearance, params.join_lam};
  }
  if (params.roadmap_lam > 0) {
    road_mult = ClearanceCost{rm.clearance, params.roadmap_lam};
  }

  if (params.join == Join::Best) {
    // the Python passes np.ones for an unweighted side
    LayeredResult res =
        roadmap_search(rm.safe, rm.skeleton, start, goal, leg_mult.value_or(UnitCost{}),
                       road_mult.value_or(UnitCost{}));
    out.expansions += res.expansions;
    if (!res.found()) {
      return fail("roadmap unreachable or disconnected");
    }
    for (const int8_t layer : res.layer) {
      out.entry_px += layer == 0 ? 1 : 0;
      out.exit_px += layer == 2 ? 1 : 0;
    }
    out.path = std::move(res.path);
    out.plan_s = seconds_since(t0);
    return out;
  }

  SearchQuery to_roadmap;
  to_roadmap.goal_mask = rm.skeleton;
  to_roadmap.cost_mult = leg_mult;
  to_roadmap.start = start;
  const SearchResult entry_leg = search(rm.safe, to_roadmap);
  to_roadmap.start = goal;
  const SearchResult exit_leg = search(rm.safe, to_roadmap);
  out.expansions += entry_leg.expansions + exit_leg.expansions;
  if (!entry_leg.found() || !exit_leg.found()) {
    return fail("cannot reach roadmap");
  }
  SearchQuery along;
  along.start = entry_leg.path.back();
  along.goal = exit_leg.path.back();
  along.corner_ok = rm.safe;
  along.cost_mult = road_mult;
  const SearchResult road = search(rm.skeleton, along);
  out.expansions += road.expansions;
  if (!road.found()) {
    return fail("roadmap disconnected");
  }
  // the entry leg, then the roadmap without its first pixel, then the exit leg
  // reversed without its roadmap pixel
  out.path.reserve(entry_leg.path.size() + road.path.size() + exit_leg.path.size() - 2);
  out.path.insert(out.path.end(), entry_leg.path.begin(), entry_leg.path.end());
  out.path.insert(out.path.end(), road.path.begin() + 1, road.path.end());
  out.path.insert(out.path.end(), exit_leg.path.rbegin() + 1, exit_leg.path.rend());
  out.entry_px = static_cast<int64_t>(entry_leg.path.size()) - 1;
  out.exit_px = static_cast<int64_t>(exit_leg.path.size()) - 1;
  out.plan_s = seconds_since(t0);
  return out;
}

PlanResult astar_plan(GridView<const uint8_t> safe, Cell start, Cell goal) {
  check_endpoints(safe, start, goal);
  const auto t0 = Clock::now();
  SearchQuery query;
  query.start = start;
  query.goal = goal;
  SearchResult res = search(safe, query);
  PlanResult out;
  out.path = std::move(res.path);
  out.expansions = res.expansions;
  out.plan_s = seconds_since(t0);
  return out;
}

PlanResult weighted_astar_plan(GridView<const uint8_t> safe, GridView<const double> clearance,
                               Cell start, Cell goal, double lam) {
  check_endpoints(safe, start, goal);
  const auto t0 = Clock::now();
  if (lam < 0) {
    throw std::invalid_argument("lam must be >= 0");
  }
  SearchQuery query;
  query.start = start;
  query.goal = goal;
  query.cost_mult = ClearanceCost{clearance, lam};  // clearance_cost, read per pixel
  SearchResult res = search(safe, query);
  PlanResult out;
  out.path = std::move(res.path);
  out.expansions = res.expansions;
  out.weighted_cost = res.cost;
  out.plan_s = seconds_since(t0);
  return out;
}

}  // namespace voronav
