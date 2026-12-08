#ifndef SIL_BSPLINE_SAT_HPP
#define SIL_BSPLINE_SAT_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "graph_search.hpp"
#include "sil_planner_abi.h"

namespace sil_bspline {

struct Pt2 {
    double x, y;
};

inline double cross2(const Pt2& o, const Pt2& a, const Pt2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

inline int32_t convex_hull_2d(const double* pts, int32_t n_pts, int32_t stride, Pt2* out_hull) {
    Pt2 buf[32];
    std::vector<Pt2> dyn;
    Pt2* p = buf;
    if (n_pts > 32) {
        dyn.resize(static_cast<size_t>(n_pts));
        p = dyn.data();
    }
    for (int32_t i = 0; i < n_pts; ++i) {
        p[i].x = pts[i * stride];
        p[i].y = pts[i * stride + 1];
    }
    std::sort(p, p + n_pts, [](const Pt2& a, const Pt2& b) {
        return (a.x < b.x) || (a.x == b.x && a.y < b.y);
    });
    int32_t m = 0;
    for (int32_t i = 0; i < n_pts; ++i) {
        if (m == 0 || p[i].x != p[m - 1].x || p[i].y != p[m - 1].y) {
            p[m++] = p[i];
        }
    }
    if (m <= 2) {
        for (int32_t i = 0; i < m; ++i) out_hull[i] = p[i];
        return m;
    }
    int32_t k = 0;
    for (int32_t i = 0; i < m; ++i) {
        while (k >= 2 && cross2(out_hull[k - 2], out_hull[k - 1], p[i]) <= 0.0) --k;
        out_hull[k++] = p[i];
    }
    for (int32_t i = m - 2, t = k + 1; i >= 0; --i) {
        while (k >= t && cross2(out_hull[k - 2], out_hull[k - 1], p[i]) <= 0.0) --k;
        out_hull[k++] = p[i];
    }
    return k - 1;
}

inline int32_t hull_free(const double* pts, int32_t n_pts, int32_t stride_doubles, const SilGridView* grid) {
    if (!pts || !grid || !grid->safe || n_pts <= 0 || stride_doubles < 2 ||
        grid->nx <= 0 || grid->ny <= 0 || grid->res <= 0.0) {
        return 0;
    }
    double min_x = pts[0], max_x = pts[0];
    double min_y = pts[1], max_y = pts[1];
    for (int32_t i = 1; i < n_pts; ++i) {
        const double x = pts[i * stride_doubles];
        const double y = pts[i * stride_doubles + 1];
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }

    const double inv_res = 1.0 / grid->res;
    const int32_t lo0 = static_cast<int32_t>(std::floor((min_x - grid->lo_x) * inv_res - 1e-8));
    const int32_t lo1 = static_cast<int32_t>(std::floor((min_y - grid->lo_y) * inv_res - 1e-8));
    const int32_t hi0 = static_cast<int32_t>(std::floor((max_x - grid->lo_x) * inv_res + 1e-8));
    const int32_t hi1 = static_cast<int32_t>(std::floor((max_y - grid->lo_y) * inv_res + 1e-8));
    if (lo0 < 0 || lo1 < 0 || hi0 >= grid->nx || hi1 >= grid->ny) {
        return 0;
    }

    const int32_t ny = grid->ny;
    const uint8_t* safe = grid->safe;

    /* Fast AABB certificate: if every cell in AABB is safe, convex hull is strictly safe. */
    bool any_unsafe = false;
    for (int32_t ix = lo0; ix <= hi0 && !any_unsafe; ++ix) {
        const uint8_t* row = safe + ix * ny;
        for (int32_t iy = lo1; iy <= hi1; ++iy) {
            if (!row[iy]) { any_unsafe = true; break; }
        }
    }
    if (!any_unsafe) return 1;

    Pt2 hull_stack[64];
    std::vector<Pt2> hull_dyn;
    Pt2* hull = hull_stack;
    if (n_pts * 2 > 64) {
        hull_dyn.resize(static_cast<size_t>(n_pts * 2));
        hull = hull_dyn.data();
    }
    const int32_t nh = convex_hull_2d(pts, n_pts, stride_doubles, hull);

    double ax[66], ay[66], pmin[66], pmax[66], sq_min_off[66], sq_max_off[66];
    std::vector<double> ax_d, ay_d, pmin_d, pmax_d, smin_d, smax_d;
    double *p_ax = ax, *p_ay = ay, *p_pmin = pmin, *p_pmax = pmax, *p_smin = sq_min_off, *p_smax = sq_max_off;
    if (nh + 2 > 66) {
        const size_t cap = static_cast<size_t>(nh + 2);
        ax_d.resize(cap); ay_d.resize(cap); pmin_d.resize(cap); pmax_d.resize(cap); smin_d.resize(cap); smax_d.resize(cap);
        p_ax = ax_d.data(); p_ay = ay_d.data(); p_pmin = pmin_d.data(); p_pmax = pmax_d.data(); p_smin = smin_d.data(); p_smax = smax_d.data();
    }

    int32_t n_axes = 0;
    p_ax[n_axes] = 1.0; p_ay[n_axes] = 0.0; ++n_axes;
    p_ax[n_axes] = 0.0; p_ay[n_axes] = 1.0; ++n_axes;
    for (int32_t i = 0; i < nh; ++i) {
        const Pt2& a = hull[i];
        const Pt2& b = hull[(i + 1) % nh];
        const double dx = b.x - a.x;
        const double dy = b.y - a.y;
        if (dx * dx + dy * dy > 1e-16) {
            p_ax[n_axes] = -dy;
            p_ay[n_axes] =  dx;
            ++n_axes;
        }
    }

    const double res = grid->res;
    for (int32_t a = 0; a < n_axes; ++a) {
        const double x_a = p_ax[a], y_a = p_ay[a];
        double mn = hull[0].x * x_a + hull[0].y * y_a;
        double mx = mn;
        for (int32_t h = 1; h < nh; ++h) {
            const double v = hull[h].x * x_a + hull[h].y * y_a;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        p_pmin[a] = mn;
        p_pmax[a] = mx;
        const double rx = x_a * res;
        const double ry = y_a * res;
        p_smin[a] = (rx < 0.0 ? rx : 0.0) + (ry < 0.0 ? ry : 0.0);
        p_smax[a] = (rx > 0.0 ? rx : 0.0) + (ry > 0.0 ? ry : 0.0);
    }

    for (int32_t ix = lo0; ix <= hi0; ++ix) {
        const uint8_t* row = safe + ix * ny;
        const double bx = grid->lo_x + static_cast<double>(ix) * res;
        for (int32_t iy = lo1; iy <= hi1; ++iy) {
            if (row[iy]) continue;
            const double by = grid->lo_y + static_cast<double>(iy) * res;
            bool intersects = true;
            for (int32_t a = 0; a < n_axes; ++a) {
                const double proj = bx * p_ax[a] + by * p_ay[a];
                if (proj + p_smax[a] < p_pmin[a] - 1e-8 || proj + p_smin[a] > p_pmax[a] + 1e-8) {
                    intersects = false;
                    break;
                }
            }
            if (intersects) return 0;
        }
    }
    return 1;
}

inline double bezier_norm_bound(const double* ctrl_xyz, int32_t n_pts, double limit) {
    if (!ctrl_xyz || n_pts <= 0) return 0.0;
    double raw_max2 = 0.0;
    for (int32_t i = 0; i < n_pts; ++i) {
        const double x = ctrl_xyz[3 * i];
        const double y = ctrl_xyz[3 * i + 1];
        const double z = ctrl_xyz[3 * i + 2];
        const double n2 = x * x + y * y + z * z;
        if (n2 > raw_max2) raw_max2 = n2;
    }
    const double raw_max = std::sqrt(raw_max2);
    if (n_pts <= 2 || (limit > 0.0 && raw_max <= limit + 1e-9)) {
        return raw_max;
    }

    if (n_pts <= 6) {
        /* Zero-allocation 4-level de Casteljau subdivision (16 pieces). */
        double bufA[16][6][3];
        double bufB[16][6][3];
        for (int32_t i = 0; i < n_pts; ++i) {
            bufA[0][i][0] = ctrl_xyz[3 * i];
            bufA[0][i][1] = ctrl_xyz[3 * i + 1];
            bufA[0][i][2] = ctrl_xyz[3 * i + 2];
        }
        int32_t count = 1;
        auto src = bufA;
        auto dst = bufB;
        for (int level = 0; level < 4; ++level) {
            for (int32_t p = 0; p < count; ++p) {
                double work[6][3];
                for (int32_t i = 0; i < n_pts; ++i) {
                    work[i][0] = src[p][i][0];
                    work[i][1] = src[p][i][1];
                    work[i][2] = src[p][i][2];
                }
                for (int d = 0; d < 3; ++d) {
                    dst[2 * p][0][d] = work[0][d];
                    dst[2 * p + 1][n_pts - 1][d] = work[n_pts - 1][d];
                }
                for (int32_t k = 1; k < n_pts; ++k) {
                    const int32_t len = n_pts - k;
                    for (int32_t i = 0; i < len; ++i) {
                        work[i][0] = 0.5 * (work[i][0] + work[i + 1][0]);
                        work[i][1] = 0.5 * (work[i][1] + work[i + 1][1]);
                        work[i][2] = 0.5 * (work[i][2] + work[i + 1][2]);
                    }
                    for (int d = 0; d < 3; ++d) {
                        dst[2 * p][k][d] = work[0][d];
                        dst[2 * p + 1][n_pts - 1 - k][d] = work[len - 1][d];
                    }
                }
            }
            count *= 2;
            std::swap(src, dst);
        }
        double mx2 = 0.0;
        for (int32_t p = 0; p < count; ++p) {
            for (int32_t i = 0; i < n_pts; ++i) {
                const double x = src[p][i][0], y = src[p][i][1], z = src[p][i][2];
                const double n2 = x * x + y * y + z * z;
                if (n2 > mx2) mx2 = n2;
            }
        }
        return std::sqrt(mx2);
    }

    /* General fallback for n_pts > 6 */
    std::vector<double> pieces(ctrl_xyz, ctrl_xyz + 3 * n_pts);
    int32_t count = 1;
    std::vector<double> work(static_cast<size_t>(3 * n_pts));
    for (int level = 0; level < 4; ++level) {
        std::vector<double> next(static_cast<size_t>(2 * count * 3 * n_pts));
        for (int32_t p = 0; p < count; ++p) {
            const double* sp = pieces.data() + p * 3 * n_pts;
            std::copy(sp, sp + 3 * n_pts, work.begin());
            double* lp = next.data() + (2 * p) * 3 * n_pts;
            double* rp = next.data() + (2 * p + 1) * 3 * n_pts;
            for (int d = 0; d < 3; ++d) {
                lp[d] = work[d];
                rp[3 * (n_pts - 1) + d] = work[3 * (n_pts - 1) + d];
            }
            for (int32_t k = 1; k < n_pts; ++k) {
                const int32_t len = n_pts - k;
                for (int32_t i = 0; i < len; ++i) {
                    for (int d = 0; d < 3; ++d) {
                        work[3 * i + d] = 0.5 * (work[3 * i + d] + work[3 * (i + 1) + d]);
                    }
                }
                for (int d = 0; d < 3; ++d) {
                    lp[3 * k + d] = work[d];
                    rp[3 * (n_pts - 1 - k) + d] = work[3 * (len - 1) + d];
                }
            }
        }
        pieces.swap(next);
        count *= 2;
    }
    double mx2 = 0.0;
    for (int32_t i = 0; i < count * n_pts; ++i) {
        const double x = pieces[3 * i], y = pieces[3 * i + 1], z = pieces[3 * i + 2];
        const double n2 = x * x + y * y + z * z;
        if (n2 > mx2) mx2 = n2;
    }
    return std::sqrt(mx2);
}

/* Cholesky solve for symmetric positive definite A (n x n) with 2 RHS columns (x, y). */
inline bool cholesky_solve_2rhs(int32_t n, const double* A, const double* rhs_x, const double* rhs_y,
                                double* out_x, double* out_y) {
    double L[24 * 24];
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int32_t k = 0; k < j; ++k) {
                sum -= L[i * n + k] * L[j * n + k];
            }
            if (i == j) {
                if (sum <= 1e-15 || !std::isfinite(sum)) return false;
                L[i * n + j] = std::sqrt(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }
    /* Forward substitution */
    double yx[24], yy[24];
    for (int32_t i = 0; i < n; ++i) {
        double sx = rhs_x[i], sy = rhs_y[i];
        for (int32_t k = 0; k < i; ++k) {
            sx -= L[i * n + k] * yx[k];
            sy -= L[i * n + k] * yy[k];
        }
        const double diag = L[i * n + i];
        yx[i] = sx / diag;
        yy[i] = sy / diag;
    }
    /* Backward substitution */
    for (int32_t i = n - 1; i >= 0; --i) {
        double sx = yx[i], sy = yy[i];
        for (int32_t k = i + 1; k < n; ++k) {
            sx -= L[k * n + i] * out_x[k];
            sy -= L[k * n + i] * out_y[k];
        }
        const double diag = L[i * n + i];
        out_x[i] = sx / diag;
        out_y[i] = sy / diag;
    }
    return true;
}

inline void sample_sdf_and_grad(double px, double py, const SilGridView* grid,
                                const float* sdf, const float* gx, const float* gy,
                                double& out_d, double& out_gx, double& out_gy) {
    const int32_t nx = grid->nx;
    const int32_t ny = grid->ny;
    double fx = (px - grid->lo_x) / grid->res - 0.5;
    double fy = (py - grid->lo_y) / grid->res - 0.5;
    fx = std::max(0.0, std::min(static_cast<double>(nx - 1) - 1e-6, fx));
    fy = std::max(0.0, std::min(static_cast<double>(ny - 1) - 1e-6, fy));
    const int32_t ix = static_cast<int32_t>(fx);
    const int32_t iy = static_cast<int32_t>(fy);
    const double tx = fx - ix;
    const double ty = fy - iy;
    const int32_t ix1 = std::min(nx - 1, ix + 1);
    const int32_t iy1 = std::min(ny - 1, iy + 1);
    const double w00 = (1.0 - tx) * (1.0 - ty);
    const double w10 = tx * (1.0 - ty);
    const double w01 = (1.0 - tx) * ty;
    const double w11 = tx * ty;
    const int32_t i00 = ix * ny + iy;
    const int32_t i10 = ix1 * ny + iy;
    const int32_t i01 = ix * ny + iy1;
    const int32_t i11 = ix1 * ny + iy1;
    out_d  = w00 * sdf[i00] + w10 * sdf[i10] + w01 * sdf[i01] + w11 * sdf[i11];
    out_gx = w00 * gx[i00]  + w10 * gx[i10]  + w01 * gx[i01]  + w11 * gx[i11];
    out_gy = w00 * gy[i00]  + w10 * gy[i10]  + w01 * gy[i01]  + w11 * gy[i11];
}

inline void bspline_kinematic_ratios(const double* Q_xyz, int32_t M, double dt,
                                     double max_vel, double max_acc, double max_jerk,
                                     bool check_only,
                                     double& r_v, double& r_a, double& r_j) {
    r_v = r_a = r_j = 0.0;
    const double inv_dt = 1.0 / dt;
    const double inv6 = 1.0 / 6.0;
    const double v_lim = check_only ? max_vel : -1.0;

    for (int32_t s = 0; s < M; ++s) {
        const double* q0 = Q_xyz + 3 * s;
        const double* q1 = Q_xyz + 3 * (s + 1);
        const double* q2 = Q_xyz + 3 * (s + 2);
        const double* q3 = Q_xyz + 3 * (s + 3);

        double c[4][3];
        for (int d = 0; d < 3; ++d) {
            c[0][d] = (q0[d] + 4.0 * q1[d] + q2[d]) * inv6;
            c[1][d] = (4.0 * q1[d] + 2.0 * q2[d]) * inv6;
            c[2][d] = (2.0 * q1[d] + 4.0 * q2[d]) * inv6;
            c[3][d] = (q1[d] + 4.0 * q2[d] + q3[d]) * inv6;
        }
        double d1[3][3], d2[2][3], d3[3];
        for (int i = 0; i < 3; ++i)
            for (int d = 0; d < 3; ++d)
                d1[i][d] = (3.0 * inv_dt) * (c[i + 1][d] - c[i][d]);
        for (int i = 0; i < 2; ++i)
            for (int d = 0; d < 3; ++d)
                d2[i][d] = (2.0 * inv_dt) * (d1[i + 1][d] - d1[i][d]);
        for (int d = 0; d < 3; ++d)
            d3[d] = inv_dt * (d2[1][d] - d2[0][d]);

        const double a0_n2 = d2[0][0]*d2[0][0] + d2[0][1]*d2[0][1] + d2[0][2]*d2[0][2];
        const double a1_n2 = d2[1][0]*d2[1][0] + d2[1][1]*d2[1][1] + d2[1][2]*d2[1][2];
        const double ra_c = std::sqrt(std::max(a0_n2, a1_n2)) / max_acc;
        const double rj_c = std::sqrt(d3[0]*d3[0] + d3[1]*d3[1] + d3[2]*d3[2]) / max_jerk;
        if (ra_c > r_a) r_a = ra_c;
        if (rj_c > r_j) r_j = rj_c;
        if (check_only && (r_a > 1.0 + 1e-6 || r_j > 1.0 + 1e-6)) {
            r_v = 2.0;
            return;
        }
        const double rv_c = bezier_norm_bound(&d1[0][0], 3, v_lim) / max_vel;
        if (rv_c > r_v) r_v = rv_c;
        if (check_only && r_v > 1.0 + 1e-6) {
            return;
        }
    }
}

inline int32_t solve_bspline_prefix(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    const float* sdf, const float* gx, const float* gy,
    const double* sub_points_xyz, int32_t num_pts,
    const SilBsplineParams* params,
    double* out_dt,
    double* out_Q_xyz, int32_t max_ctrl, int32_t* out_num_ctrl
) {
    if (!grid || !grid->safe || !sub_points_xyz || !params || !out_dt || !out_Q_xyz || !out_num_ctrl || num_pts < 2) {
        return SIL_INVALID_ARG;
    }
    if (eng && eng->is_cancelled(job_epoch)) return SIL_CANCELLED;

    /* Arc length and segment count M in [5, 22] */
    std::vector<double> cum(static_cast<size_t>(num_pts), 0.0);
    for (int32_t i = 1; i < num_pts; ++i) {
        const double dx = sub_points_xyz[3 * i]     - sub_points_xyz[3 * (i - 1)];
        const double dy = sub_points_xyz[3 * i + 1] - sub_points_xyz[3 * (i - 1) + 1];
        cum[i] = cum[i - 1] + std::hypot(dx, dy);
    }
    const double arc = cum.back();
    if (arc < 1e-6) return SIL_NO_SOLUTION;

    const int32_t M = std::max(5, std::min(22, static_cast<int32_t>(std::nearbyint(arc / 0.28)) + 2));
    const int32_t N = M + 3;
    const int32_t n_f = M - 3; /* <= 19 */
    if (N > max_ctrl) return SIL_BUFFER_TOO_SMALL;

    /* Build smoothness H = 4 * D3^T D3 + 1 * D2^T D2 for size N <= 25 */
    double H[26 * 26];
    std::memset(H, 0, sizeof(H));
    const double w_jerk = 4.0, w_acc = 1.0;
    const double c3[4] = {1.0, -3.0, 3.0, -1.0};
    for (int32_t i = 0; i < M; ++i) {
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                H[(i + a) * N + (i + b)] += w_jerk * c3[a] * c3[b];
    }
    const double c2[3] = {1.0, -2.0, 1.0};
    for (int32_t i = 0; i < M + 1; ++i) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                H[(i + a) * N + (i + b)] += w_acc * c2[a] * c2[b];
    }

    double H_ff[24 * 24];
    double H_fb[24 * 6];
    const int32_t fixed_idx[6] = {0, 1, 2, M, M + 1, M + 2};
    for (int32_t i = 0; i < n_f; ++i) {
        for (int32_t j = 0; j < n_f; ++j) {
            H_ff[i * n_f + j] = H[(i + 3) * N + (j + 3)];
        }
        for (int32_t j = 0; j < 6; ++j) {
            H_fb[i * 6 + j] = H[(i + 3) * N + fixed_idx[j]];
        }
    }

    /* Sample polyline uniformly into M+1 points; R_f = poly_ref[2..M-2] */
    double R_f_x[24], R_f_y[24];
    for (int32_t k = 2; k <= M - 2; ++k) {
        const double s = arc * (static_cast<double>(k) / static_cast<double>(M));
        auto it = std::upper_bound(cum.begin(), cum.end(), s);
        int32_t idx = static_cast<int32_t>(it - cum.begin()) - 1;
        idx = std::max(0, std::min(num_pts - 2, idx));
        const double seg = cum[idx + 1] - cum[idx];
        const double t = (seg > 1e-9) ? ((s - cum[idx]) / seg) : 0.0;
        R_f_x[k - 2] = (1.0 - t) * sub_points_xyz[3 * idx]     + t * sub_points_xyz[3 * (idx + 1)];
        R_f_y[k - 2] = (1.0 - t) * sub_points_xyz[3 * idx + 1] + t * sub_points_xyz[3 * (idx + 1) + 1];
    }

    const double height = sub_points_xyz[2];
    const double p0x = sub_points_xyz[0], p0y = sub_points_xyz[1];
    const double pendx = sub_points_xyz[3 * (num_pts - 1)], pendy = sub_points_xyz[3 * (num_pts - 1) + 1];
    const double d_target = std::max(0.14, 2.5 * grid->res);
    const double max_push_off = 0.45;
    const double dt_lb = (params->min_duration > 0.0) ? (params->min_duration / static_cast<double>(M)) : 0.0;
    const bool is_handover = (params->is_handover != 0);
    const double inv6 = 1.0 / 6.0;
    const double inv_res = 1.0 / grid->res;

    /* Returns SIL_OK, SIL_NO_SOLUTION, SIL_NEED_SDF, or SIL_CANCELLED */
    auto solve_for_dt = [&](double dt, double* Q_full) -> int32_t {
        if (eng && eng->is_cancelled(job_epoch)) return SIL_CANCELLED;
        double q0x, q0y, q1x, q1y, q2x, q2y;
        if (is_handover) {
            const double dt2 = dt * dt;
            q1x = p0x - (dt2 / 6.0) * params->a0[0];
            q1y = p0y - (dt2 / 6.0) * params->a0[1];
            q0x = p0x - dt * params->v0[0] + (dt2 / 3.0) * params->a0[0];
            q0y = p0y - dt * params->v0[1] + (dt2 / 3.0) * params->a0[1];
            q2x = p0x + dt * params->v0[0] + (dt2 / 3.0) * params->a0[0];
            q2y = p0y + dt * params->v0[1] + (dt2 / 3.0) * params->a0[1];
            const double b_fixed[6] = {
                p0x, p0y,
                (4.0 * q1x + 2.0 * q2x) * inv6, (4.0 * q1y + 2.0 * q2y) * inv6,
                (2.0 * q1x + 4.0 * q2x) * inv6, (2.0 * q1y + 4.0 * q2y) * inv6
            };
            if (!hull_free(b_fixed, 3, 2, grid)) return SIL_NO_SOLUTION;
        } else {
            q0x = q1x = q2x = p0x;
            q0y = q1y = q2y = p0y;
        }

        const double Q_bx[6] = {q0x, q1x, q2x, pendx, pendx, pendx};
        const double Q_by[6] = {q0y, q1y, q2y, pendy, pendy, pendy};
        double base_rhs_x[24], base_rhs_y[24];
        for (int32_t i = 0; i < n_f; ++i) {
            double sx = 0.0, sy = 0.0;
            for (int32_t j = 0; j < 6; ++j) {
                sx -= H_fb[i * 6 + j] * Q_bx[j];
                sy -= H_fb[i * 6 + j] * Q_by[j];
            }
            base_rhs_x[i] = sx;
            base_rhs_y[i] = sy;
        }

        double w_r[24], R_cx[24], R_cy[24];
        for (int32_t i = 0; i < n_f; ++i) {
            w_r[i] = 0.08;
            R_cx[i] = R_f_x[i];
            R_cy[i] = R_f_y[i];
        }

        for (int32_t i = 0; i < N; ++i) Q_full[3 * i + 2] = height;
        Q_full[0] = q0x; Q_full[1] = q0y;
        Q_full[3] = q1x; Q_full[4] = q1y;
        Q_full[6] = q2x; Q_full[7] = q2y;
        Q_full[3 * M] = pendx; Q_full[3 * M + 1] = pendy;
        Q_full[3 * (M + 1)] = pendx; Q_full[3 * (M + 1) + 1] = pendy;
        Q_full[3 * (M + 2)] = pendx; Q_full[3 * (M + 2) + 1] = pendy;

        double A[24 * 24], rhs_x[24], rhs_y[24], qfx[24], qfy[24];
        for (int32_t it = 0; it < 8; ++it) {
            for (int32_t i = 0; i < n_f; ++i) {
                for (int32_t j = 0; j < n_f; ++j) {
                    A[i * n_f + j] = H_ff[i * n_f + j];
                }
                A[i * n_f + i] += w_r[i];
                rhs_x[i] = base_rhs_x[i] + w_r[i] * R_cx[i];
                rhs_y[i] = base_rhs_y[i] + w_r[i] * R_cy[i];
            }
            if (!cholesky_solve_2rhs(n_f, A, rhs_x, rhs_y, qfx, qfy)) {
                return SIL_NO_SOLUTION;
            }
            for (int32_t i = 0; i < n_f; ++i) {
                Q_full[3 * (i + 3)]     = qfx[i];
                Q_full[3 * (i + 3) + 1] = qfy[i];
            }

            bool touched[26];
            std::memset(touched, 0, sizeof(touched));
            bool any_bad = false;
            for (int32_t s = 0; s < M; ++s) {
                const double* s0 = Q_full + 3 * s;
                const double* s1 = Q_full + 3 * (s + 1);
                const double* s2 = Q_full + 3 * (s + 2);
                const double* s3 = Q_full + 3 * (s + 3);
                const double span_xy[8] = {
                    (s0[0] + 4.0 * s1[0] + s2[0]) * inv6, (s0[1] + 4.0 * s1[1] + s2[1]) * inv6,
                    (4.0 * s1[0] + 2.0 * s2[0]) * inv6,   (4.0 * s1[1] + 2.0 * s2[1]) * inv6,
                    (2.0 * s1[0] + 4.0 * s2[0]) * inv6,   (2.0 * s1[1] + 4.0 * s2[1]) * inv6,
                    (s1[0] + 4.0 * s2[0] + s3[0]) * inv6, (s1[1] + 4.0 * s2[1] + s3[1]) * inv6
                };
                if (!hull_free(span_xy, 4, 2, grid)) {
                    any_bad = true;
                    for (int32_t idx = s; idx <= s + 3; ++idx) {
                        if (idx >= 3 && idx < M) touched[idx] = true;
                    }
                }
            }
            if (!any_bad) return SIL_OK;

            if (it == 6) {
                for (int32_t i = 0; i < n_f; ++i) {
                    R_cx[i] = R_f_x[i];
                    R_cy[i] = R_f_y[i];
                    if (touched[i + 3]) w_r[i] = 1e6;
                }
            } else {
                if (!sdf || !gx || !gy) {
                    return SIL_NEED_SDF;
                }
                for (int32_t idx = 3; idx < M; ++idx) {
                    if (!touched[idx]) continue;
                    const int32_t fi = idx - 3;
                    const double qx = Q_full[3 * idx];
                    const double qy = Q_full[3 * idx + 1];
                    double d_q, g_x, g_y;
                    sample_sdf_and_grad(qx, qy, grid, sdf, gx, gy, d_q, g_x, g_y);
                    const double gn = std::hypot(g_x, g_y);
                    if (d_q < d_target && gn > 1e-4) {
                        const double ghx = g_x / gn, ghy = g_y / gn;
                        const double step = std::min(0.20, std::max(0.05, (d_target - d_q) * 0.90));
                        const double bx = (d_q < 0.04) ? qx : R_cx[fi];
                        const double by = (d_q < 0.04) ? qy : R_cy[fi];
                        double cand_x = bx + ghx * step;
                        double cand_y = by + ghy * step;
                        const double off_x = cand_x - R_f_x[fi];
                        const double off_y = cand_y - R_f_y[fi];
                        const double off_n = std::hypot(off_x, off_y);
                        if (off_n > max_push_off) {
                            const double sc = max_push_off / off_n;
                            cand_x = R_f_x[fi] + off_x * sc;
                            cand_y = R_f_y[fi] + off_y * sc;
                        }
                        const int32_t cix = static_cast<int32_t>(std::floor((cand_x - grid->lo_x) * inv_res));
                        const int32_t ciy = static_cast<int32_t>(std::floor((cand_y - grid->lo_y) * inv_res));
                        if (cix >= 0 && cix < grid->nx && ciy >= 0 && ciy < grid->ny &&
                            grid->safe[cix * grid->ny + ciy]) {
                            double d_cur, d_cand, dummy1, dummy2;
                            sample_sdf_and_grad(R_cx[fi], R_cy[fi], grid, sdf, gx, gy, d_cur, dummy1, dummy2);
                            sample_sdf_and_grad(cand_x, cand_y, grid, sdf, gx, gy, d_cand, dummy1, dummy2);
                            if (d_cand > d_cur + 1e-4) {
                                R_cx[fi] = cand_x;
                                R_cy[fi] = cand_y;
                            }
                        }
                    }
                    w_r[fi] = std::min(2e4, std::max(2.5, w_r[fi] * 4.5));
                }
            }
        }
        return SIL_NO_SOLUTION;
    };

    double Q_cand[26 * 3];
    double Q_best[26 * 3];

    if (!is_handover) {
        int32_t rc = solve_for_dt(1.0, Q_cand);
        if (rc != SIL_OK) return rc;
        double r_v, r_a, r_j;
        bspline_kinematic_ratios(Q_cand, M, 1.0, params->max_vel, params->max_acc, params->max_jerk, false, r_v, r_a, r_j);
        double dt = std::max(0.08, r_v);
        dt = std::max(dt, std::sqrt(r_a));
        dt = std::max(dt, std::cbrt(r_j));
        dt = std::max(dt, dt_lb);
        *out_dt = dt;
        *out_num_ctrl = N;
        std::memcpy(out_Q_xyz, Q_cand, static_cast<size_t>(3 * N) * sizeof(double));
        return SIL_OK;
    }

    const double dt_lo = std::max(0.10, arc / (static_cast<double>(M) * params->max_vel) * 0.60);
    double dt_hi = std::min(1.6, std::max(dt_lo * 5.0, arc / (static_cast<double>(M) * std::max(0.08, 0.25 * params->max_vel)) + 0.35));
    if (dt_lb > 0.0) {
        dt_hi = std::min(2.0, std::max(dt_hi, dt_lb * 1.15));
    }
    const double dt_sync_lo = (dt_lb > 0.0) ? std::max(dt_lo, dt_lb) : dt_lo;

    double grid_sync[8];
    int32_t n_sync = 1;
    if (dt_hi > dt_sync_lo + 1e-6) {
        n_sync = 8;
        const double ratio = std::pow(dt_hi / dt_sync_lo, 1.0 / 7.0);
        for (int i = 0; i < 8; ++i) {
            grid_sync[i] = (i == 7) ? dt_hi : (dt_sync_lo * std::pow(ratio, i));
        }
    } else {
        grid_sync[0] = dt_sync_lo;
    }

    int32_t best_sync_idx = -1;
    double best_dt = 0.0;
    for (int32_t idx = 0; idx < n_sync; ++idx) {
        const double dt_val = grid_sync[idx];
        int32_t rc = solve_for_dt(dt_val, Q_cand);
        if (rc == SIL_CANCELLED || rc == SIL_NEED_SDF) return rc;
        if (rc != SIL_OK) continue;
        double r_v, r_a, r_j;
        bspline_kinematic_ratios(Q_cand, M, dt_val, params->max_vel, params->max_acc, params->max_jerk, true, r_v, r_a, r_j);
        if (r_v <= 1.0 + 1e-6 && r_a <= 1.0 + 1e-6 && r_j <= 1.0 + 1e-6) {
            best_sync_idx = idx;
            best_dt = dt_val;
            std::memcpy(Q_best, Q_cand, static_cast<size_t>(3 * N) * sizeof(double));
            break;
        }
    }

    if (best_sync_idx < 0) {
        if (dt_lb > dt_lo + 1e-6) {
            /* geomspace(dt_lo, dt_sync_lo, 5)[-2::-1] -> indices 3, 2, 1, 0 */
            const double ratio = std::pow(dt_sync_lo / dt_lo, 1.0 / 4.0);
            for (int i = 3; i >= 0; --i) {
                const double dt_val = (i == 0) ? dt_lo : (dt_lo * std::pow(ratio, i));
                int32_t rc = solve_for_dt(dt_val, Q_cand);
                if (rc == SIL_CANCELLED || rc == SIL_NEED_SDF) return rc;
                if (rc != SIL_OK) continue;
                double r_v, r_a, r_j;
                bspline_kinematic_ratios(Q_cand, M, dt_val, params->max_vel, params->max_acc, params->max_jerk, true, r_v, r_a, r_j);
                if (r_v <= 1.0 + 1e-6 && r_a <= 1.0 + 1e-6 && r_j <= 1.0 + 1e-6) {
                    *out_dt = dt_val;
                    *out_num_ctrl = N;
                    std::memcpy(out_Q_xyz, Q_cand, static_cast<size_t>(3 * N) * sizeof(double));
                    return SIL_OK;
                }
            }
        }
        return SIL_NO_SOLUTION;
    }

    if (best_sync_idx > 0) {
        double lo_dt = grid_sync[best_sync_idx - 1];
        double hi_dt = best_dt;
        if (hi_dt - lo_dt > 1e-4) {
            for (int b = 0; b < 2; ++b) {
                const double mid = 0.5 * (lo_dt + hi_dt);
                int32_t rc = solve_for_dt(mid, Q_cand);
                if (rc == SIL_CANCELLED || rc == SIL_NEED_SDF) return rc;
                if (rc == SIL_OK) {
                    double r_v, r_a, r_j;
                    bspline_kinematic_ratios(Q_cand, M, mid, params->max_vel, params->max_acc, params->max_jerk, true, r_v, r_a, r_j);
                    if (r_v <= 1.0 + 1e-6 && r_a <= 1.0 + 1e-6 && r_j <= 1.0 + 1e-6) {
                        best_dt = mid;
                        std::memcpy(Q_best, Q_cand, static_cast<size_t>(3 * N) * sizeof(double));
                        hi_dt = mid;
                        continue;
                    }
                }
                lo_dt = mid;
            }
        }
    }

    *out_dt = best_dt;
    *out_num_ctrl = N;
    std::memcpy(out_Q_xyz, Q_best, static_cast<size_t>(3 * N) * sizeof(double));
    return SIL_OK;
}

} /* namespace sil_bspline */

#endif /* SIL_BSPLINE_SAT_HPP */
