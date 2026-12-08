#ifndef SIL_GRAPH_SEARCH_HPP
#define SIL_GRAPH_SEARCH_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#include "sil_planner_abi.h"

struct SilEngine {
    std::atomic<uint64_t> active_epoch{0};

    /* Reusable scratch buffers owned exclusively by the single worker thread. */
    std::vector<double>  g_cost;
    std::vector<uint8_t> closed;
    std::vector<int32_t> prev;
    std::vector<int32_t> target_slot;
    std::vector<double>  penalty;
    std::vector<int32_t> path_rev;

    struct DijkstraNode {
        double  cost;
        int32_t cell;
        bool operator>(const DijkstraNode& o) const {
            if (cost != o.cost) return cost > o.cost;
            return cell > o.cell;
        }
    };

    struct AStarNode {
        double  f;
        double  g;
        int32_t cell;
        bool operator>(const AStarNode& o) const {
            if (f != o.f) return f > o.f;
            if (g != o.g) return g > o.g;
            return cell > o.cell;
        }
    };

    std::vector<DijkstraNode> d_heap_buf;
    std::vector<AStarNode>    a_heap_buf;

    inline bool is_cancelled(uint64_t job_epoch) const {
        if (job_epoch == 0) return false;
        return active_epoch.load(std::memory_order_relaxed) != job_epoch;
    }

    void ensure_grid_scratch(int32_t total, bool need_prev, bool need_target_slot, bool need_penalty) {
        const size_t sz = static_cast<size_t>(total);
        g_cost.assign(sz, std::numeric_limits<double>::infinity());
        closed.assign(sz, 0);
        if (need_prev) {
            prev.assign(sz, -1);
        }
        if (need_target_slot) {
            target_slot.assign(sz, 0);
        }
        if (need_penalty && penalty.size() < sz) {
            penalty.resize(sz);
        }
    }
};

namespace sil_graph {

constexpr double kSqrt2 = 1.4142135623730951;

inline int32_t shortest_safe_paths(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    const int32_t* goal_xy, int32_t num_goals,
    double* out_dists,
    int32_t* out_prev
) {
    if (!grid || !grid->safe || grid->nx <= 0 || grid->ny <= 0 || grid->res <= 0.0) {
        return SIL_INVALID_ARG;
    }
    if (num_goals < 0 || (num_goals > 0 && (!goal_xy || !out_dists))) {
        return SIL_INVALID_ARG;
    }

    const int32_t nx = grid->nx;
    const int32_t ny = grid->ny;
    const int32_t total = nx * ny;
    const uint8_t* free_mask = grid->safe;
    const double nan_val = std::numeric_limits<double>::quiet_NaN();

    for (int32_t k = 0; k < num_goals; ++k) {
        out_dists[k] = nan_val;
    }
    if (out_prev) {
        std::fill(out_prev, out_prev + total, -1);
    }

    if (start_x < 0 || start_x >= nx || start_y < 0 || start_y >= ny) {
        return SIL_OK;
    }
    const int32_t origin = start_x * ny + start_y;
    if (!free_mask[origin] || num_goals == 0) {
        return SIL_OK;
    }

    SilEngine local_eng;
    SilEngine& e = eng ? *eng : local_eng;
    if (e.is_cancelled(job_epoch)) return SIL_CANCELLED;

    e.ensure_grid_scratch(total, out_prev != nullptr, true, false);
    auto& g_cost = e.g_cost;
    auto& closed = e.closed;
    auto& prev   = e.prev;
    auto& is_tgt = e.target_slot;

    int32_t unique_targets = 0;
    for (int32_t k = 0; k < num_goals; ++k) {
        int32_t gx = goal_xy[2 * k];
        int32_t gy = goal_xy[2 * k + 1];
        if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) {
            int32_t gi = gx * ny + gy;
            if (free_mask[gi] && is_tgt[gi] == 0) {
                is_tgt[gi] = 1;
                ++unique_targets;
            }
        }
    }
    if (unique_targets == 0) {
        return SIL_OK;
    }

    g_cost[origin] = 0.0;
    int32_t found = 0;
    if (is_tgt[origin]) {
        is_tgt[origin] = 2; /* settled */
        ++found;
    }

    if (found < unique_targets) {
        e.d_heap_buf.clear();
        auto cmp = std::greater<SilEngine::DijkstraNode>{};
        e.d_heap_buf.push_back({0.0, origin});
        int32_t pops = 0;
        const bool record_prev = (out_prev != nullptr);

        auto relax = [&](int32_t cell, int32_t nb, double alt) {
            if (!closed[nb] && free_mask[nb] && alt < g_cost[nb]) {
                g_cost[nb] = alt;
                if (record_prev) prev[nb] = cell;
                e.d_heap_buf.push_back({alt, nb});
                std::push_heap(e.d_heap_buf.begin(), e.d_heap_buf.end(), cmp);
            }
        };

        while (!e.d_heap_buf.empty()) {
            std::pop_heap(e.d_heap_buf.begin(), e.d_heap_buf.end(), cmp);
            auto cur = e.d_heap_buf.back();
            e.d_heap_buf.pop_back();
            const int32_t cell = cur.cell;
            if (closed[cell]) continue;
            closed[cell] = 1;

            if (is_tgt[cell] == 1) {
                is_tgt[cell] = 2;
                ++found;
                if (found == unique_targets) break;
            }

            ++pops;
            if ((pops & 255) == 0 && e.is_cancelled(job_epoch)) {
                return SIL_CANCELLED;
            }

            const int32_t x = cell / ny;
            const int32_t y = cell - x * ny;
            const bool up = (x + 1 < nx);
            const bool dn = (x > 0);
            const bool rt = (y + 1 < ny);
            const bool lt = (y > 0);
            const double cost = cur.cost;

            if (up) relax(cell, cell + ny, cost + 1.0);
            if (dn) relax(cell, cell - ny, cost + 1.0);
            if (rt) relax(cell, cell + 1,  cost + 1.0);
            if (lt) relax(cell, cell - 1,  cost + 1.0);

            if (up && rt && free_mask[cell + ny] && free_mask[cell + 1]) {
                relax(cell, cell + ny + 1, cost + kSqrt2);
            }
            if (up && lt && free_mask[cell + ny] && free_mask[cell - 1]) {
                relax(cell, cell + ny - 1, cost + kSqrt2);
            }
            if (dn && rt && free_mask[cell - ny] && free_mask[cell + 1]) {
                relax(cell, cell - ny + 1, cost + kSqrt2);
            }
            if (dn && lt && free_mask[cell - ny] && free_mask[cell - 1]) {
                relax(cell, cell - ny - 1, cost + kSqrt2);
            }
        }
    }

    const double res = grid->res;
    for (int32_t k = 0; k < num_goals; ++k) {
        int32_t gx = goal_xy[2 * k];
        int32_t gy = goal_xy[2 * k + 1];
        if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) {
            int32_t gi = gx * ny + gy;
            if (is_tgt[gi] == 2) {
                out_dists[k] = g_cost[gi] * res;
            }
        }
    }
    if (out_prev) {
        std::copy(prev.begin(), prev.begin() + total, out_prev);
    }
    return SIL_OK;
}

inline int32_t shortest_safe_astar(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    int32_t goal_x, int32_t goal_y,
    double* out_dist_m
) {
    if (!grid || !grid->safe || !out_dist_m || grid->nx <= 0 || grid->ny <= 0 || grid->res <= 0.0) {
        return SIL_INVALID_ARG;
    }
    if (start_x == goal_x && start_y == goal_y) {
        *out_dist_m = 0.0;
        return SIL_OK;
    }
    const int32_t nx = grid->nx;
    const int32_t ny = grid->ny;
    const int32_t total = nx * ny;
    const uint8_t* free_mask = grid->safe;
    if (start_x < 0 || start_x >= nx || start_y < 0 || start_y >= ny ||
        goal_x  < 0 || goal_x  >= nx || goal_y  < 0 || goal_y  >= ny) {
        return SIL_NO_SOLUTION;
    }
    const int32_t origin = start_x * ny + start_y;
    const int32_t goal   = goal_x  * ny + goal_y;
    if (!free_mask[origin] || !free_mask[goal]) {
        return SIL_NO_SOLUTION;
    }

    SilEngine local_eng;
    SilEngine& e = eng ? *eng : local_eng;
    if (e.is_cancelled(job_epoch)) return SIL_CANCELLED;

    e.ensure_grid_scratch(total, false, false, false);
    auto& g_cost = e.g_cost;
    auto& closed = e.closed;
    g_cost[origin] = 0.0;

    e.a_heap_buf.clear();
    auto cmp = std::greater<SilEngine::AStarNode>{};
    e.a_heap_buf.push_back({std::hypot(double(start_x - goal_x), double(start_y - goal_y)), 0.0, origin});
    int32_t pops = 0;

    auto relax = [&](int32_t nb, int32_t nx_c, int32_t ny_c, double alt) {
        if (!closed[nb] && free_mask[nb] && alt < g_cost[nb]) {
            g_cost[nb] = alt;
            double h = std::hypot(double(nx_c - goal_x), double(ny_c - goal_y));
            e.a_heap_buf.push_back({alt + h, alt, nb});
            std::push_heap(e.a_heap_buf.begin(), e.a_heap_buf.end(), cmp);
        }
    };

    while (!e.a_heap_buf.empty()) {
        std::pop_heap(e.a_heap_buf.begin(), e.a_heap_buf.end(), cmp);
        auto cur = e.a_heap_buf.back();
        e.a_heap_buf.pop_back();
        const int32_t cell = cur.cell;
        if (closed[cell]) continue;
        if (cell == goal) {
            *out_dist_m = cur.g * grid->res;
            return SIL_OK;
        }
        closed[cell] = 1;
        ++pops;
        if ((pops & 255) == 0 && e.is_cancelled(job_epoch)) {
            return SIL_CANCELLED;
        }

        const int32_t x = cell / ny;
        const int32_t y = cell - x * ny;
        const bool up = (x + 1 < nx);
        const bool dn = (x > 0);
        const bool rt = (y + 1 < ny);
        const bool lt = (y > 0);
        const double cost = cur.g;

        if (up) relax(cell + ny, x + 1, y,     cost + 1.0);
        if (dn) relax(cell - ny, x - 1, y,     cost + 1.0);
        if (rt) relax(cell + 1,  x,     y + 1, cost + 1.0);
        if (lt) relax(cell - 1,  x,     y - 1, cost + 1.0);

        if (up && rt && free_mask[cell + ny] && free_mask[cell + 1]) {
            relax(cell + ny + 1, x + 1, y + 1, cost + kSqrt2);
        }
        if (up && lt && free_mask[cell + ny] && free_mask[cell - 1]) {
            relax(cell + ny - 1, x + 1, y - 1, cost + kSqrt2);
        }
        if (dn && rt && free_mask[cell - ny] && free_mask[cell + 1]) {
            relax(cell - ny + 1, x - 1, y + 1, cost + kSqrt2);
        }
        if (dn && lt && free_mask[cell - ny] && free_mask[cell - 1]) {
            relax(cell - ny - 1, x - 1, y - 1, cost + kSqrt2);
        }
    }
    return SIL_NO_SOLUTION;
}

inline int32_t clearance_astar(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    int32_t goal_x, int32_t goal_y,
    double margin_m, double penalty_weight,
    int32_t* out_path_xy, int32_t max_points, int32_t* out_len
) {
    if (!grid || !grid->safe || !grid->esdf_obs || !out_len || grid->nx <= 0 || grid->ny <= 0 || grid->res <= 0.0) {
        return SIL_INVALID_ARG;
    }
    *out_len = 0;
    if (start_x == goal_x && start_y == goal_y) {
        *out_len = 1;
        if (max_points < 1 || !out_path_xy) return SIL_BUFFER_TOO_SMALL;
        out_path_xy[0] = goal_x;
        out_path_xy[1] = goal_y;
        return SIL_OK;
    }

    const int32_t nx = grid->nx;
    const int32_t ny = grid->ny;
    const int32_t total = nx * ny;
    const uint8_t* free_mask = grid->safe;
    if (start_x < 0 || start_x >= nx || start_y < 0 || start_y >= ny ||
        goal_x  < 0 || goal_x  >= nx || goal_y  < 0 || goal_y  >= ny) {
        return SIL_NO_SOLUTION;
    }
    const int32_t origin = start_x * ny + start_y;
    const int32_t goal   = goal_x  * ny + goal_y;
    if (!free_mask[origin] || !free_mask[goal]) {
        return SIL_NO_SOLUTION;
    }

    SilEngine local_eng;
    SilEngine& e = eng ? *eng : local_eng;
    if (e.is_cancelled(job_epoch)) return SIL_CANCELLED;

    e.ensure_grid_scratch(total, true, false, true);
    auto& g_cost  = e.g_cost;
    auto& closed  = e.closed;
    auto& prev    = e.prev;
    auto& penalty = e.penalty;

    const float* esdf = grid->esdf_obs;
    const double inv_res = 1.0 / grid->res;
    for (int32_t i = 0; i < total; ++i) {
        double diff = (margin_m - static_cast<double>(esdf[i])) * inv_res;
        penalty[i] = (diff > 0.0) ? (penalty_weight * diff) : 0.0;
    }

    g_cost[origin] = 0.0;
    e.a_heap_buf.clear();
    auto cmp = std::greater<SilEngine::AStarNode>{};
    e.a_heap_buf.push_back({std::hypot(double(start_x - goal_x), double(start_y - goal_y)), 0.0, origin});
    int32_t pops = 0;

    auto relax = [&](int32_t cell, int32_t nb, int32_t nx_c, int32_t ny_c, double step_cost) {
        if (!closed[nb] && free_mask[nb]) {
            double alt = step_cost + penalty[nb];
            if (alt < g_cost[nb]) {
                g_cost[nb] = alt;
                prev[nb] = cell;
                double h = std::hypot(double(nx_c - goal_x), double(ny_c - goal_y));
                e.a_heap_buf.push_back({alt + h, alt, nb});
                std::push_heap(e.a_heap_buf.begin(), e.a_heap_buf.end(), cmp);
            }
        }
    };

    while (!e.a_heap_buf.empty()) {
        std::pop_heap(e.a_heap_buf.begin(), e.a_heap_buf.end(), cmp);
        auto cur = e.a_heap_buf.back();
        e.a_heap_buf.pop_back();
        const int32_t cell = cur.cell;
        if (closed[cell]) continue;
        closed[cell] = 1;
        ++pops;
        if ((pops & 255) == 0 && e.is_cancelled(job_epoch)) {
            return SIL_CANCELLED;
        }
        if (cell == goal) {
            e.path_rev.clear();
            int32_t c = goal;
            while (c != -1) {
                e.path_rev.push_back(c);
                c = prev[c];
            }
            const int32_t len = static_cast<int32_t>(e.path_rev.size());
            *out_len = len;
            if (len > max_points || !out_path_xy) {
                return SIL_BUFFER_TOO_SMALL;
            }
            for (int32_t i = 0; i < len; ++i) {
                int32_t idx = e.path_rev[len - 1 - i];
                int32_t cx = idx / ny;
                int32_t cy = idx - cx * ny;
                out_path_xy[2 * i]     = cx;
                out_path_xy[2 * i + 1] = cy;
            }
            return SIL_OK;
        }

        const int32_t x = cell / ny;
        const int32_t y = cell - x * ny;
        const bool up = (x + 1 < nx);
        const bool dn = (x > 0);
        const bool rt = (y + 1 < ny);
        const bool lt = (y > 0);
        const double cost = cur.g;

        if (up) relax(cell, cell + ny, x + 1, y,     cost + 1.0);
        if (dn) relax(cell, cell - ny, x - 1, y,     cost + 1.0);
        if (rt) relax(cell, cell + 1,  x,     y + 1, cost + 1.0);
        if (lt) relax(cell, cell - 1,  x,     y - 1, cost + 1.0);

        if (up && rt && free_mask[cell + ny] && free_mask[cell + 1]) {
            relax(cell, cell + ny + 1, x + 1, y + 1, cost + kSqrt2);
        }
        if (up && lt && free_mask[cell + ny] && free_mask[cell - 1]) {
            relax(cell, cell + ny - 1, x + 1, y - 1, cost + kSqrt2);
        }
        if (dn && rt && free_mask[cell - ny] && free_mask[cell + 1]) {
            relax(cell, cell - ny + 1, x - 1, y + 1, cost + kSqrt2);
        }
        if (dn && lt && free_mask[cell - ny] && free_mask[cell - 1]) {
            relax(cell, cell - ny - 1, x - 1, y - 1, cost + kSqrt2);
        }
    }
    return SIL_NO_SOLUTION;
}

} /* namespace sil_graph */

#endif /* SIL_GRAPH_SEARCH_HPP */
