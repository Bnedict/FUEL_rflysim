#include "sil_planner_abi.h"
#include "graph_search.hpp"
#include "viewpoint_los.hpp"
#include "bspline_sat.hpp"

extern "C" {

SIL_API uint32_t sil_abi_version(void) {
    return SIL_ABI_VERSION;
}

SIL_API SilEngine* sil_engine_create(void) {
    return new SilEngine();
}

SIL_API void sil_engine_destroy(SilEngine* eng) {
    delete eng;
}

SIL_API void sil_engine_set_active_epoch(SilEngine* eng, uint64_t epoch) {
    if (eng) {
        eng->active_epoch.store(epoch, std::memory_order_release);
    }
}

SIL_API uint64_t sil_engine_get_active_epoch(const SilEngine* eng) {
    return eng ? eng->active_epoch.load(std::memory_order_acquire) : 0ULL;
}

SIL_API int32_t sil_shortest_safe_paths(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    const int32_t* goal_xy, int32_t num_goals,
    double* out_dists,
    int32_t* out_prev
) {
    return sil_graph::shortest_safe_paths(
        eng, job_epoch, grid, start_x, start_y, goal_xy, num_goals, out_dists, out_prev
    );
}

SIL_API int32_t sil_shortest_safe_astar(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    int32_t goal_x, int32_t goal_y,
    double* out_dist_m
) {
    return sil_graph::shortest_safe_astar(
        eng, job_epoch, grid, start_x, start_y, goal_x, goal_y, out_dist_m
    );
}

SIL_API int32_t sil_clearance_astar(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    int32_t goal_x, int32_t goal_y,
    double margin_m, double penalty_weight,
    int32_t* out_path_xy, int32_t max_points, int32_t* out_len
) {
    return sil_graph::clearance_astar(
        eng, job_epoch, grid, start_x, start_y, goal_x, goal_y,
        margin_m, penalty_weight, out_path_xy, max_points, out_len
    );
}

SIL_API int32_t sil_batch_los_visible(
    SilEngine* eng, uint64_t job_epoch,
    const int8_t* occ_grid, int32_t nx, int32_t ny,
    double res, double lo_x, double lo_y,
    const double* vp_xy, int32_t num_vp,
    const double* target_xy, int32_t num_targets,
    double view_range_m,
    uint8_t* out_vis
) {
    return sil_view::batch_los_visible(
        eng, job_epoch, occ_grid, nx, ny, res, lo_x, lo_y,
        vp_xy, num_vp, target_xy, num_targets, view_range_m, out_vis
    );
}

SIL_API int32_t sil_sample_cluster_viewpoints(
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
    return sil_view::sample_cluster_viewpoints(
        eng, job_epoch, grid, occ_grid, reachable_mask, visits, bounds4, p2_xy, centroid_xy,
        target_cells_xy, target_pts_xy, num_targets, total_cluster_cells,
        attempt_xy, attempt_seen_ids, attempt_offsets, num_attempts,
        dead_ids, num_dead, params, out_ranked, max_out, out_count
    );
}

SIL_API int32_t sil_solve_held_karp_atsp(
    SilEngine* eng, uint64_t job_epoch,
    int32_t K,
    const double* c0,
    const double* dist_matrix,
    const double* gains,
    int32_t* out_order,
    double* out_best_cost
) {
    return sil_view::solve_held_karp_atsp(
        eng, job_epoch, K, c0, dist_matrix, gains, out_order, out_best_cost
    );
}

SIL_API int32_t sil_hull_free(
    const double* pts, int32_t n_pts, int32_t stride_doubles,
    const SilGridView* grid
) {
    return sil_bspline::hull_free(pts, n_pts, stride_doubles, grid);
}

SIL_API double sil_bezier_norm_bound(
    const double* ctrl_xyz, int32_t n_pts,
    double limit
) {
    return sil_bspline::bezier_norm_bound(ctrl_xyz, n_pts, limit);
}

SIL_API int32_t sil_solve_bspline_prefix(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    const float* sdf, const float* gx, const float* gy,
    const double* sub_points_xyz, int32_t num_pts,
    const SilBsplineParams* params,
    double* out_dt,
    double* out_Q_xyz, int32_t max_ctrl, int32_t* out_num_ctrl
) {
    return sil_bspline::solve_bspline_prefix(
        eng, job_epoch, grid, sdf, gx, gy,
        sub_points_xyz, num_pts, params,
        out_dt, out_Q_xyz, max_ctrl, out_num_ctrl
    );
}

} /* extern "C" */
