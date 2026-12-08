#ifndef SIL_PLANNER_ABI_H
#define SIL_PLANNER_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define SIL_API __declspec(dllexport)
#else
#  define SIL_API __attribute__((visibility("default")))
#endif

#define SIL_ABI_VERSION 1u

enum SilStatus {
    SIL_OK               =  0,
    SIL_NO_SOLUTION      =  1,
    SIL_CANCELLED        =  2,
    SIL_NEED_SDF         =  3,
    SIL_INVALID_ARG      = -1,
    SIL_BUFFER_TOO_SMALL = -2
};

typedef struct SilEngine SilEngine;

typedef struct {
    int32_t nx;
    int32_t ny;
    double  res;
    double  lo_x;
    double  lo_y;
    const uint8_t* safe;      /* shape (nx, ny), C-contiguous, 0 or 1 */
    const float*   esdf_obs;  /* optional, shape (nx, ny), C-contiguous */
} SilGridView;

typedef struct {
    double  view_range_m;
    double  hfov_rad;
    double  d_min;
    double  d_max;
    double  d_pref;
    double  d_vp_safe;
    double  d_bnd_safe;
    double  min_travel;
    double  min_view_gain;
    int32_t is_floor;
} SilViewpointParams;

typedef struct {
    int32_t cell_x;
    int32_t cell_y;
    double  px;
    double  py;
    double  best_yaw;
    double  gain;
    int32_t fov_cnt;
    double  obs_clr;
    double  bound_clr;
    double  standoff_m;
    double  dist_eu;
    double  revisit;
} SilViewpointCand;

typedef struct {
    double  max_vel;
    double  max_acc;
    double  max_jerk;
    double  min_duration;
    int32_t is_handover;
    double  v0[3];
    double  a0[3];
} SilBsplineParams;

/* --- Engine lifecycle & lock-free cooperative cancellation --- */
SIL_API uint32_t   sil_abi_version(void);
SIL_API SilEngine* sil_engine_create(void);
SIL_API void       sil_engine_destroy(SilEngine* eng);
SIL_API void       sil_engine_set_active_epoch(SilEngine* eng, uint64_t epoch);
SIL_API uint64_t   sil_engine_get_active_epoch(const SilEngine* eng);

/* --- P0: Graph search kernels --- */
SIL_API int32_t sil_shortest_safe_paths(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    const int32_t* goal_xy, int32_t num_goals,
    double* out_dists,
    int32_t* out_prev
);

SIL_API int32_t sil_shortest_safe_astar(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    int32_t goal_x, int32_t goal_y,
    double* out_dist_m
);

SIL_API int32_t sil_clearance_astar(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    int32_t start_x, int32_t start_y,
    int32_t goal_x, int32_t goal_y,
    double margin_m, double penalty_weight,
    int32_t* out_path_xy, int32_t max_points, int32_t* out_len
);

/* --- P1: Viewpoint LOS, circular FOV window & Held-Karp ATSP --- */
SIL_API int32_t sil_batch_los_visible(
    SilEngine* eng, uint64_t job_epoch,
    const int8_t* occ_grid, int32_t nx, int32_t ny,
    double res, double lo_x, double lo_y,
    const double* vp_xy, int32_t num_vp,
    const double* target_xy, int32_t num_targets,
    double view_range_m,
    uint8_t* out_vis
);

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
);

SIL_API int32_t sil_solve_held_karp_atsp(
    SilEngine* eng, uint64_t job_epoch,
    int32_t K,
    const double* c0,
    const double* dist_matrix,
    const double* gains,
    int32_t* out_order,
    double* out_best_cost
);

/* --- P2: SAT convex-hull certification, Bezier norm bound & B-spline solver --- */
SIL_API int32_t sil_hull_free(
    const double* pts, int32_t n_pts, int32_t stride_doubles,
    const SilGridView* grid
);

SIL_API double sil_bezier_norm_bound(
    const double* ctrl_xyz, int32_t n_pts,
    double limit
);

SIL_API int32_t sil_solve_bspline_prefix(
    SilEngine* eng, uint64_t job_epoch,
    const SilGridView* grid,
    const float* sdf, const float* gx, const float* gy,
    const double* sub_points_xyz, int32_t num_pts,
    const SilBsplineParams* params,
    double* out_dt,
    double* out_Q_xyz, int32_t max_ctrl, int32_t* out_num_ctrl
);

#ifdef __cplusplus
}
#endif

#endif /* SIL_PLANNER_ABI_H */
