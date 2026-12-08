#ifndef SIL_VIEWPOINT_LOS_HPP
#define SIL_VIEWPOINT_LOS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

#include "graph_search.hpp"
#include "sil_planner_abi.h"

namespace sil_view {

constexpr double kPi    = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

inline double wrap_angle(double a) {
    return std::atan2(std::sin(a), std::cos(a));
}

inline void best_fov_window(std::vector<double>& angles, double hfov_rad, int32_t& best_cnt, double& best_yaw) {
    const int32_t n = static_cast<int32_t>(angles.size());
    if (n == 0) {
        best_cnt = 0;
        best_yaw = 0.0;
        return;
    }
    if (n == 1) {
        best_cnt = 1;
        best_yaw = angles[0];
        return;
    }
    std::sort(angles.begin(), angles.end());
    std::vector<double> ext(static_cast<size_t>(2 * n));
    for (int32_t i = 0; i < n; ++i) {
        ext[i] = angles[i];
        ext[i + n] = angles[i] + kTwoPi;
    }
    best_cnt = 0;
    best_yaw = angles[0];
    int32_t j = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (j < i) j = i;
        const double limit = ext[i] + hfov_rad + 1e-9;
        while (j < i + n && ext[j] <= limit) {
            ++j;
        }
        const int32_t cnt = j - i;
        if (cnt > best_cnt) {
            best_cnt = cnt;
            best_yaw = wrap_angle(0.5 * (ext[i] + ext[j - 1]));
        }
    }
}

/* Exact match to FrontierPolicy._batch_los_visible_multi */
inline int32_t batch_los_visible(
    SilEngine* eng, uint64_t job_epoch,
    const int8_t* occ_grid, int32_t nx, int32_t ny,
    double res, double lo_x, double lo_y,
    const double* vp_xy, int32_t num_vp,
    const double* target_xy, int32_t num_targets,
    double view_range_m,
    uint8_t* out_vis
) {
    if (!occ_grid || nx <= 0 || ny <= 0 || res <= 0.0 || num_vp < 0 || num_targets < 0) {
        return SIL_INVALID_ARG;
    }
    if (num_vp == 0 || num_targets == 0) return SIL_OK;
    if (!vp_xy || !target_xy || !out_vis) return SIL_INVALID_ARG;
    if (eng && eng->is_cancelled(job_epoch)) return SIL_CANCELLED;

    const int32_t total_pairs = num_vp * num_targets;
    std::fill(out_vis, out_vis + total_pairs, static_cast<uint8_t>(0));

    double max_d = 0.0;
    for (int32_t ci = 0; ci < num_vp; ++ci) {
        const double vx = vp_xy[2 * ci];
        const double vy = vp_xy[2 * ci + 1];
        for (int32_t mi = 0; mi < num_targets; ++mi) {
            const double d = std::hypot(target_xy[2 * mi] - vx, target_xy[2 * mi + 1] - vy);
            if (d <= view_range_m + 1e-6 && d >= 0.12 && d > max_d) {
                max_d = d;
            }
        }
    }
    if (max_d <= 0.0) return SIL_OK;
    if (max_d > view_range_m) max_d = view_range_m;

    const int32_t n_steps = std::max(2, static_cast<int32_t>(std::ceil(max_d / (res * 0.85))));
    const double inv_denom = 1.0 / static_cast<double>(n_steps + 1);
    const double inv_res = 1.0 / res;

    for (int32_t ci = 0; ci < num_vp; ++ci) {
        if ((ci & 7) == 0 && eng && eng->is_cancelled(job_epoch)) return SIL_CANCELLED;
        const double vx = vp_xy[2 * ci];
        const double vy = vp_xy[2 * ci + 1];
        for (int32_t mi = 0; mi < num_targets; ++mi) {
            const double dx = target_xy[2 * mi] - vx;
            const double dy = target_xy[2 * mi + 1] - vy;
            const double d = std::hypot(dx, dy);
            if (d > view_range_m + 1e-6 || d < 0.12) continue;

            bool clear = true;
            for (int32_t s = 1; s <= n_steps; ++s) {
                const double u = static_cast<double>(s) * inv_denom;
                const double sx = vx + dx * u;
                const double sy = vy + dy * u;
                const int32_t ix = static_cast<int32_t>(std::floor((sx - lo_x) * inv_res + 1e-9));
                const int32_t iy = static_cast<int32_t>(std::floor((sy - lo_y) * inv_res + 1e-9));
                if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || occ_grid[ix * ny + iy] != 0) {
                    clear = false;
                    break;
                }
            }
            if (clear) {
                out_vis[ci * num_targets + mi] = 1;
            }
        }
    }
    return SIL_OK;
}

inline int32_t sample_cluster_viewpoints(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    const int8_t* occ_grid,
    const uint8_t* reachable_mask,
    const int16_t* visits,
    const double* bounds4,
    const double* p2_xy,
    const double* centroid_xy,
    const int32_t* target_cells_xy,
    const double* target_pts_xy,
    int32_t num_targets,
    int32_t total_cluster_cells,
    const double* attempt_xy,
    const int64_t* attempt_seen_ids,
    const int32_t* attempt_offsets,
    int32_t num_attempts,
    const int64_t* dead_ids,
    int32_t num_dead,
    const SilViewpointParams* params,
    SilViewpointCand* out_ranked,
    int32_t max_out,
    int32_t* out_count
) {
    if (!grid || !grid->safe || !grid->esdf_obs || !occ_grid || !reachable_mask || !visits ||
        !bounds4 || !p2_xy || !centroid_xy || !target_cells_xy || !target_pts_xy ||
        !params || !out_count || num_targets <= 0) {
        return SIL_INVALID_ARG;
    }
    *out_count = 0;
    if (eng && eng->is_cancelled(job_epoch)) return SIL_CANCELLED;

    const int32_t nx = grid->nx;
    const int32_t ny = grid->ny;
    const double res = grid->res;
    const double inv_res = 1.0 / res;
    const double lo0 = grid->lo_x;
    const double lo1 = grid->lo_y;
    const double b0 = bounds4[0], b1 = bounds4[1], b2 = bounds4[2], b3 = bounds4[3];
    const double p2x = p2_xy[0], p2y = p2_xy[1];
    const double cx_m = centroid_xy[0], cy_m = centroid_xy[1];
    const bool is_floor = (params->is_floor != 0);

    std::vector<int64_t> t_ids(static_cast<size_t>(num_targets));
    for (int32_t m = 0; m < num_targets; ++m) {
        t_ids[m] = static_cast<int64_t>(target_cells_xy[2 * m]) * static_cast<int64_t>(ny)
                 + static_cast<int64_t>(target_cells_xy[2 * m + 1]);
    }
    const double scale_factor = static_cast<double>(total_cluster_cells) / static_cast<double>(std::max(1, num_targets));

    double cos_a[12], sin_a[12];
    for (int i = 0; i < 12; ++i) {
        double a = -kPi + kTwoPi * (static_cast<double>(i) / 12.0);
        cos_a[i] = std::cos(a);
        sin_a[i] = std::sin(a);
    }

    double primary_radii[3];
    int32_t n_primary = 3;
    double fallback_radii[2];
    int32_t n_fallback = 0;
    if (is_floor) {
        primary_radii[0] = 0.45; primary_radii[1] = 0.75; primary_radii[2] = 1.05;
        fallback_radii[0] = 0.25; n_fallback = 1;
    } else {
        primary_radii[0] = params->d_min;
        primary_radii[1] = 0.5 * (params->d_min + params->d_max);
        primary_radii[2] = params->d_max;
        fallback_radii[0] = 0.65; fallback_radii[1] = 0.85; n_fallback = 2;
    }

    struct ThrPair { double obs, bnd; };
    ThrPair raw_pairs[4] = {
        {params->d_vp_safe, params->d_bnd_safe},
        {params->d_vp_safe, std::min(params->d_bnd_safe, 0.35)},
        {std::min(params->d_vp_safe, 0.15), std::min(params->d_bnd_safe, 0.25)},
        {std::min(params->d_vp_safe, 0.08), std::min(params->d_bnd_safe, 0.15)},
    };
    std::vector<ThrPair> thresholds;
    for (int i = 0; i < 4; ++i) {
        bool dup = false;
        for (const auto& t : thresholds) {
            if (t.obs == raw_pairs[i].obs && t.bnd == raw_pairs[i].bnd) { dup = true; break; }
        }
        if (!dup) thresholds.push_back(raw_pairs[i]);
    }

    const int32_t min_vis = (num_targets >= 2)
        ? std::max(2, static_cast<int32_t>(std::ceil(0.20 * static_cast<double>(num_targets))))
        : 1;
    const double min_gain_thr = params->min_view_gain * (is_floor ? 0.25 : 1.0);

    std::unordered_set<int64_t> dead_set;
    if (!is_floor && dead_ids && num_dead > 0) {
        dead_set.reserve(static_cast<size_t>(num_dead * 2));
        for (int32_t i = 0; i < num_dead; ++i) dead_set.insert(dead_ids[i]);
    }

    struct RawCand {
        int32_t ix, iy;
        double obs_clr, bnd_clr, dist_eu, r, vpx, vpy;
    };
    struct RankedCand {
        SilViewpointCand c;
        double r_obs_round;
        double r_neg_revisit;
        double r_neg_standoff_pen;
        double r_neg_dist;
    };

    std::vector<RawCand> cands;
    std::vector<double> vp_xy;
    std::vector<uint8_t> vis_mat;
    std::vector<double> bearings;
    std::vector<RankedCand> ranked;
    std::unordered_set<int64_t> seen_cells;
    std::unordered_set<int64_t> seen_ref;

    for (int pass = 0; pass < 2; ++pass) {
        const double* radii = (pass == 0) ? primary_radii : fallback_radii;
        const int32_t n_rad = (pass == 0) ? n_primary : n_fallback;
        for (const auto& thr : thresholds) {
            if (eng && eng->is_cancelled(job_epoch)) return SIL_CANCELLED;
            cands.clear();
            seen_cells.clear();
            for (int32_t ri = 0; ri < n_rad; ++ri) {
                const double r = radii[ri];
                for (int ai = 0; ai < 12; ++ai) {
                    const double px = cx_m + r * cos_a[ai];
                    const double py = cy_m + r * sin_a[ai];
                    const int32_t ix = static_cast<int32_t>(std::floor((px - lo0) * inv_res + 1e-9));
                    const int32_t iy = static_cast<int32_t>(std::floor((py - lo1) * inv_res + 1e-9));
                    const int64_t key = (static_cast<int64_t>(ix) << 32) | static_cast<uint32_t>(iy);
                    if (!seen_cells.insert(key).second) continue;
                    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) continue;
                    const int32_t flat = ix * ny + iy;
                    if (!grid->safe[flat] || !reachable_mask[flat]) continue;
                    const double obs_clr = static_cast<double>(grid->esdf_obs[flat]);
                    if (obs_clr < thr.obs - 1e-6) continue;
                    const double vpx = lo0 + (static_cast<double>(ix) + 0.5) * res;
                    const double vpy = lo1 + (static_cast<double>(iy) + 0.5) * res;
                    const double bnd_clr = std::min(std::min(vpx - b0, b2 - vpx), std::min(vpy - b1, b3 - vpy));
                    if (bnd_clr < thr.bnd - 1e-6) continue;
                    const double dist_eu = std::hypot(vpx - p2x, vpy - p2y);
                    if (dist_eu < params->min_travel) continue;
                    cands.push_back({ix, iy, obs_clr, bnd_clr, dist_eu, r, vpx, vpy});
                }
            }
            if (cands.empty()) continue;

            const int32_t n_c = static_cast<int32_t>(cands.size());
            vp_xy.resize(static_cast<size_t>(2 * n_c));
            for (int32_t i = 0; i < n_c; ++i) {
                vp_xy[2 * i]     = cands[i].vpx;
                vp_xy[2 * i + 1] = cands[i].vpy;
            }
            vis_mat.resize(static_cast<size_t>(n_c * num_targets));
            int32_t los_rc = batch_los_visible(
                eng, job_epoch, occ_grid, nx, ny, res, lo0, lo1,
                vp_xy.data(), n_c, target_pts_xy, num_targets, params->view_range_m, vis_mat.data()
            );
            if (los_rc != SIL_OK) return los_rc;

            ranked.clear();
            for (int32_t i = 0; i < n_c; ++i) {
                const uint8_t* vis_row = vis_mat.data() + i * num_targets;
                bool any_vis = false;
                for (int32_t m = 0; m < num_targets; ++m) {
                    if (vis_row[m]) { any_vis = true; break; }
                }
                if (!any_vis) continue;

                const auto& rc = cands[i];
                seen_ref.clear();
                if (!is_floor && !dead_set.empty()) {
                    seen_ref.insert(dead_set.begin(), dead_set.end());
                }
                if (num_attempts > 0 && attempt_xy && attempt_offsets) {
                    for (int32_t a = 0; a < num_attempts; ++a) {
                        const double ddx = attempt_xy[2 * a]     - rc.vpx;
                        const double ddy = attempt_xy[2 * a + 1] - rc.vpy;
                        if (ddx * ddx + ddy * ddy < 1.8225) {
                            const int32_t s0 = attempt_offsets[a];
                            const int32_t s1 = attempt_offsets[a + 1];
                            for (int32_t k = s0; k < s1; ++k) {
                                seen_ref.insert(attempt_seen_ids[k]);
                            }
                        }
                    }
                }

                bearings.clear();
                for (int32_t m = 0; m < num_targets; ++m) {
                    if (!vis_row[m]) continue;
                    if (!seen_ref.empty() && seen_ref.count(t_ids[m])) continue;
                    bearings.push_back(std::atan2(target_pts_xy[2 * m + 1] - rc.vpy,
                                                  target_pts_xy[2 * m]     - rc.vpx));
                }
                if (static_cast<int32_t>(bearings.size()) < min_vis) continue;

                const double revisit = static_cast<double>(visits[rc.ix * ny + rc.iy]);
                if (revisit >= 4.0 && static_cast<int32_t>(bearings.size()) < std::max(2, min_vis + 1)) continue;

                int32_t fov_cnt = 0;
                double best_yaw = 0.0;
                best_fov_window(bearings, params->hfov_rad, fov_cnt, best_yaw);
                if (fov_cnt < min_vis) continue;

                const double eff_gain = static_cast<double>(fov_cnt) * scale_factor * (is_floor ? 0.25 : 1.0);
                if (eff_gain < min_gain_thr - 1e-6) continue;

                SilViewpointCand vc;
                vc.cell_x     = rc.ix;
                vc.cell_y     = rc.iy;
                vc.px         = rc.vpx;
                vc.py         = rc.vpy;
                vc.best_yaw   = best_yaw;
                vc.gain       = eff_gain;
                vc.fov_cnt    = fov_cnt;
                vc.obs_clr    = rc.obs_clr;
                vc.bound_clr  = rc.bnd_clr;
                vc.standoff_m = rc.r;
                vc.dist_eu    = rc.dist_eu;
                vc.revisit    = revisit;

                RankedCand rk;
                rk.c = vc;
                rk.r_obs_round = std::round(std::min(rc.obs_clr, 0.50) * 100.0) / 100.0;
                rk.r_neg_revisit = -revisit;
                rk.r_neg_standoff_pen = -std::abs(rc.r - params->d_pref);
                rk.r_neg_dist = -rc.dist_eu;
                ranked.push_back(rk);
            }

            if (!ranked.empty()) {
                std::stable_sort(ranked.begin(), ranked.end(), [](const RankedCand& a, const RankedCand& b) {
                    if (a.c.fov_cnt != b.c.fov_cnt) return a.c.fov_cnt > b.c.fov_cnt;
                    if (a.r_obs_round != b.r_obs_round) return a.r_obs_round > b.r_obs_round;
                    if (a.r_neg_revisit != b.r_neg_revisit) return a.r_neg_revisit > b.r_neg_revisit;
                    if (a.r_neg_standoff_pen != b.r_neg_standoff_pen) return a.r_neg_standoff_pen > b.r_neg_standoff_pen;
                    return a.r_neg_dist > b.r_neg_dist;
                });
                const int32_t n_out = std::min(max_out, static_cast<int32_t>(ranked.size()));
                for (int32_t i = 0; i < n_out; ++i) {
                    out_ranked[i] = ranked[i].c;
                }
                *out_count = n_out;
                return SIL_OK;
            }
        }
    }
    return SIL_NO_SOLUTION;
}

inline int32_t solve_held_karp_atsp(
    SilEngine* eng, uint64_t job_epoch,
    int32_t K,
    const double* c0,
    const double* dist_matrix,
    const double* gains,
    int32_t* out_order,
    double* out_best_cost
) {
    if (K <= 0 || K > 14 || !c0 || !dist_matrix || !gains || !out_order || !out_best_cost) {
        return SIL_INVALID_ARG;
    }
    if (K == 1) {
        out_order[0] = 0;
        *out_best_cost = c0[0];
        return SIL_OK;
    }
    const int32_t n_masks = 1 << K;
    const int32_t full = n_masks - 1;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double>  dp(static_cast<size_t>(n_masks * K), inf);
    std::vector<int32_t> prev_node(static_cast<size_t>(n_masks * K), -1);

    for (int32_t i = 0; i < K; ++i) {
        dp[(1 << i) * K + i] = c0[i];
    }

    for (int32_t m = 1; m <= full; ++m) {
        if ((m & 15) == 0 && eng && eng->is_cancelled(job_epoch)) return SIL_CANCELLED;
        const int32_t row_off = m * K;
        for (int32_t last = 0; last < K; ++last) {
            const double cur = dp[row_off + last];
            if (!std::isfinite(cur)) continue;
            const double* d_row = dist_matrix + last * K;
            int32_t b = full ^ m;
            while (b) {
                const int32_t lsb = b & -b;
#if defined(__GNUC__) || defined(__clang__)
                const int32_t nxt = __builtin_ctz(static_cast<unsigned int>(lsb));
#else
                int32_t nxt = 0;
                int32_t tmp = lsb;
                while ((tmp >>= 1) != 0) ++nxt;
#endif
                b ^= lsb;
                const int32_t nm = m | lsb;
                const double nc = cur + d_row[nxt];
                const int32_t idx = nm * K + nxt;
                if (nc < dp[idx]) {
                    dp[idx] = nc;
                    prev_node[idx] = last;
                }
            }
        }
    }

    int32_t best_last = 0;
    double best_cost = dp[full * K + 0];
    double best_gain = gains[0];
    for (int32_t i = 1; i < K; ++i) {
        const double c = dp[full * K + i];
        if (c < best_cost || (c == best_cost && gains[i] > best_gain)) {
            best_cost = c;
            best_gain = gains[i];
            best_last = i;
        }
    }
    *out_best_cost = best_cost;

    int32_t mask = full;
    int32_t cur = best_last;
    for (int32_t pos = K - 1; pos >= 0; --pos) {
        out_order[pos] = cur;
        const int32_t p = prev_node[mask * K + cur];
        mask ^= (1 << cur);
        cur = p;
    }
    return SIL_OK;
}

} /* namespace sil_view */

#endif /* SIL_VIEWPOINT_LOS_HPP */
