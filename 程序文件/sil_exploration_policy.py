"""Standard 2D FUEL-aligned frontier clustering, stand-off viewpoint sampling & open-loop ATSP.

Follows HKUST FUEL (Zhou et al., RA-L 2021, frontier_finder.cpp + exploration_manager.cpp):
1. 8-connected frontier clustering + recursive PCA splitting for large frontiers.
2. Cylindrical stand-off viewpoint sampling around each cluster centroid (r in [d_min, d_max])
   with hard obstacle+fence ESDF clearance filtering (esdf_obs >= d_vp_safe) and graceful
   tight-corridor fallback per cluster.
3. Vectorized Line-of-Sight (LOS) visibility check against actual cluster frontier cells +
   exact O(K log K) circular sliding-window optimal yaw inside camera HFOV
   (eliminates the 1/r wall-hugging ray-count bias).
4. Visited-observation memory to suppress dormant/unobservable shadow frontiers.
5. Exact Held-Karp open-loop ATSP returning the full ordered tour [vp_1, vp_2, ...],
   eliminating ad-hoc second-viewpoint chaining heuristics.
"""
from functools import lru_cache
import heapq
import math
import time
import cv2
import numpy as np
from sil_view_refinement import layered_selection

try:
    import sil_cpp_runtime as _sil_cpp
except ImportError:
    _sil_cpp = None


def _cpp_backend():
    return None if _sil_cpp is None else _sil_cpp.get_backend()


@lru_cache(maxsize=64)
def _los_u_steps(n_steps):
    return np.linspace(0.0, 1.0, int(n_steps) + 2)[1:-1]


class PlanCancelled(Exception):
    """Raised cooperatively when an in-flight background planning job is cancelled."""


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _best_fov_window(angles, hfov_rad):
    """Exact O(K log K) circular sliding window maximizing visible cells inside HFOV."""
    n = len(angles)
    if n == 0:
        return 0, 0.0
    if n == 1:
        return 1, float(angles[0])
    ang = np.sort(np.asarray(angles, dtype=float))
    ext = np.concatenate([ang, ang + 2.0 * math.pi])
    best_cnt = 0
    best_yaw = float(ang[0])
    j = 0
    for i in range(n):
        if j < i:
            j = i
        limit = ext[i] + hfov_rad + 1e-9
        while j < i + n and ext[j] <= limit:
            j += 1
        cnt = j - i
        if cnt > best_cnt:
            best_cnt = cnt
            best_yaw = _wrap(0.5 * (ext[i] + ext[j - 1]))
    return int(best_cnt), float(best_yaw)


def _pca_split_cells(cells, points, max_size_m, min_cells):
    """Recursively split a frontier cluster along its principal axis when extent > max_size_m."""
    if len(cells) < 2 * min_cells:
        return [(cells, points)]
    mean = points.mean(axis=0)
    centered = points - mean
    cov = (centered.T @ centered) / max(1, len(points))
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ axis
    span = float(proj.max() - proj.min())
    if span <= max_size_m:
        return [(cells, points)]
    left_mask = proj < 0.0
    right_mask = ~left_mask
    if int(np.count_nonzero(left_mask)) < min_cells or int(np.count_nonzero(right_mask)) < min_cells:
        return [(cells, points)]
    return (
        _pca_split_cells(cells[left_mask], points[left_mask], max_size_m, min_cells)
        + _pca_split_cells(cells[right_mask], points[right_mask], max_size_m, min_cells)
    )


class IncrementalFISCache:
    """Changed-bbox incremental Frontier Information Structure (FUEL-style).

    Owned exclusively by the single planning thread (or sync FrontierPolicy).
    Retains frontier clusters and their stand-off viewpoint pools across planning
    cycles, invalidating only clusters whose physical sensor/LOS support intersects
    the occupancy/safe diff bounding box or new observation attempts.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.grid_meta = None       # (nx, ny, res, lo0, lo1, max_size_m, min_cells)
        self.prev_g = None          # int8 (nx, ny)
        self.prev_safe = None       # bool (nx, ny)
        self.clusters = []          # list of cluster dicts with cell_bbox & vp_cache
        self.last_stats = {'mode': 'cold', 'reused_clusters': 0, 'recomputed_clusters': 0, 'reused_vps': 0}

    @staticmethod
    def _cluster_cell_bbox(cells):
        xs = cells[:, 0]
        ys = cells[:, 1]
        return (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))

    @staticmethod
    def _bbox_intersects(a, b):
        return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2])

    def update_clusters(self, g, safe, min_cells, max_size_m):
        """Return (clusters, vp_dirty_cell_bbox_or_None) using changed-bbox incremental update."""
        nx, ny = g.g.shape
        res = float(g.res)
        lo0, lo1 = float(g.lo[0]), float(g.lo[1])
        meta = (nx, ny, res, lo0, lo1, float(max_size_m), int(min_cells))

        def _extract_roi(x0, x1, y0, y1):
            sub_g = g.g[x0:x1, y0:y1]
            free = (sub_g == 0).astype('uint8')
            unknown = (sub_g == -1).astype('uint8')
            frontier = free & cv2.dilate(unknown, np.ones((3, 3), dtype='uint8'))
            if not np.any(frontier):
                return [], False
            # Check if any frontier touches an interior ROI border (not the outer grid boundary).
            touches_border = (
                (x0 > 0 and bool(np.any(frontier[0, :])))
                or (x1 < nx and bool(np.any(frontier[-1, :])))
                or (y0 > 0 and bool(np.any(frontier[:, 0])))
                or (y1 < ny and bool(np.any(frontier[:, -1])))
            )
            count, labels = cv2.connectedComponents(frontier, connectivity=8)
            out = []
            if count > 1:
                fx, fy = np.nonzero(labels > 0)
                if len(fx):
                    lids = labels[fx, fy]
                    order = np.argsort(lids, kind='mergesort')
                    fx, fy, lids = fx[order], fy[order], lids[order]
                    splits = np.flatnonzero(np.diff(lids)) + 1
                    starts = np.r_[0, splits]
                    ends = np.r_[splits, len(lids)]
                    for s_i, e_i in zip(starts.tolist(), ends.tolist()):
                        if e_i - s_i < min_cells:
                            continue
                        cells = np.column_stack((fx[s_i:e_i] + x0, fy[s_i:e_i] + y0)).astype(np.int32)
                        pts = g.lo[None, :] + (cells.astype(float) + 0.5) * res
                        for sub_c, sub_p in _pca_split_cells(cells, pts, max_size_m, min_cells):
                            out.append({
                                'cells': sub_c,
                                'points': sub_p,
                                'centroid': sub_p.mean(axis=0),
                                'cell_bbox': self._cluster_cell_bbox(sub_c),
                                'is_floor': False,
                                'vp_cache': None,
                            })
            return out, touches_border

        # Cold start or geometry change -> full extraction
        if self.grid_meta != meta or self.prev_g is None or self.prev_safe is None:
            fresh, _ = _extract_roi(0, nx, 0, ny)
            self.grid_meta = meta
            self.prev_g = g.g.copy()
            self.prev_safe = safe.copy()
            self.clusters = fresh
            self.last_stats = {
                'mode': 'full_cold',
                'reused_clusters': 0,
                'recomputed_clusters': len(fresh),
                'reused_vps': 0,
            }
            return self.clusters, (0, nx - 1, 0, ny - 1)

        diff_g = (g.g != self.prev_g)
        diff_s = (safe != self.prev_safe)
        diff_any = diff_g | diff_s
        if not np.any(diff_any):
            self.last_stats = {
                'mode': 'exact_hit',
                'reused_clusters': len(self.clusters),
                'recomputed_clusters': 0,
                'reused_vps': 0,
            }
            return self.clusters, None

        dx, dy = np.nonzero(diff_any)
        d_bbox = (int(dx.min()), int(dx.max()), int(dy.min()), int(dy.max()))

        # Frontier membership changes only if g changed; safe-only changes keep clusters intact.
        if not np.any(diff_g):
            self.prev_safe = safe.copy()
            self.last_stats = {
                'mode': 'safe_only',
                'reused_clusters': len(self.clusters),
                'recomputed_clusters': 0,
                'reused_vps': 0,
            }
            return self.clusters, d_bbox

        gx_d, gy_d = np.nonzero(diff_g)
        gx0, gx1, gy0, gy1 = int(gx_d.min()), int(gx_d.max()), int(gy_d.min()), int(gy_d.max())
        # Physical ROI padding: 1 cluster span + 2 cells for 8-connected frontier dilation.
        pad = int(math.ceil(max_size_m / res)) + 2
        rx0 = max(0, gx0 - pad)
        rx1 = min(nx, gx1 + pad + 1)
        ry0 = max(0, gy0 - pad)
        ry1 = min(ny, gy1 + pad + 1)

        # If dirty ROI already covers >65% of grid area, full extraction is simpler and avoids border splits.
        roi_area = (rx1 - rx0) * (ry1 - ry0)
        use_full = (roi_area * 100 >= nx * ny * 65)
        fresh = None
        if not use_full:
            roi_clusters, touches_border = _extract_roi(rx0, rx1, ry0, ry1)
            if not touches_border:
                roi_bbox = (rx0, rx1 - 1, ry0, ry1 - 1)
                kept = [cl for cl in self.clusters if not self._bbox_intersects(cl['cell_bbox'], roi_bbox)]
                self.clusters = sorted(kept + roi_clusters, key=lambda c: c['cell_bbox'])
                self.prev_g = g.g.copy()
                self.prev_safe = safe.copy()
                self.last_stats = {
                    'mode': 'incremental_roi',
                    'reused_clusters': len(kept),
                    'recomputed_clusters': len(roi_clusters),
                    'reused_vps': 0,
                }
                return self.clusters, d_bbox

        # Fallback to full extraction when a frontier spans the ROI border or ROI is huge,
        # while still preserving vp_cache on clusters outside the viewpoint-dirty bbox.
        fresh, _ = _extract_roi(0, nx, 0, ny)
        old_by_bbox = {cl['cell_bbox']: cl for cl in self.clusters if cl.get('vp_cache') is not None}
        reused_c = 0
        for cl in fresh:
            old = old_by_bbox.get(cl['cell_bbox'])
            if old is not None and len(old['cells']) == len(cl['cells']):
                cl['vp_cache'] = old['vp_cache']
                reused_c += 1
        self.clusters = fresh
        self.prev_g = g.g.copy()
        self.prev_safe = safe.copy()
        self.last_stats = {
            'mode': 'full_with_vp_reuse',
            'reused_clusters': reused_c,
            'recomputed_clusters': len(fresh) - reused_c,
            'reused_vps': 0,
        }
        return self.clusters, d_bbox


class FrontierPolicy:
    """Standard 2D FUEL frontier clustering, stand-off sampling, and open-loop ATSP policy."""

    def __init__(self):
        self.signature = None
        self.labels = None
        self.groups = 0
        self.decisions = 0
        self.status = {}
        self.selected = None
        self.selected_yaw = None
        self.selected_tour = []
        self.attempts = []
        self._dead_unknown_cache = (0, set())
        self._tour_path_lengths = {}
        self._candidate_pools = {}
        self._attempt_csr_cache = {}
        self._fis_cache = IncrementalFISCache()

    @staticmethod
    def _get_esdf_obs(g):
        if hasattr(g, 'esdf_obs'):
            return g.esdf_obs()[0]
        obs_free = (g.g != 1).astype('uint8')
        padded = np.pad(obs_free, 1, mode='constant', constant_values=0)
        return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32) * np.float32(g.res)

    def update(self, g):
        """Extract 8-connected frontier labels whenever occupancy grid changes."""
        signature = g.g.tobytes()
        if signature == self.signature:
            return
        free = (g.g == 0).astype('uint8')
        unknown = (g.g == -1).astype('uint8')
        frontier = free & cv2.dilate(unknown, np.ones((3, 3), dtype='uint8'))
        count, self.labels = cv2.connectedComponents(frontier, connectivity=8)
        self.groups = max(0, int(count) - 1)
        self.signature = signature

    def _extract_frontier_clusters(self, g, min_cells):
        """Extract 8-connected geometric unknown-frontier clusters with PCA splitting."""
        self.update(g)
        res = float(g.res)
        max_size_m = float(g.s.get('fuel_cluster_max_size_m', 1.5))
        clusters = []
        if self.labels is not None and self.groups > 0:
            fx, fy = np.nonzero(self.labels > 0)
            if len(fx):
                lids = self.labels[fx, fy]
                order = np.argsort(lids, kind='mergesort')
                fx, fy, lids = fx[order], fy[order], lids[order]
                splits = np.flatnonzero(np.diff(lids)) + 1
                starts = np.r_[0, splits]
                ends = np.r_[splits, len(lids)]
                for s_i, e_i in zip(starts.tolist(), ends.tolist()):
                    if e_i - s_i < min_cells:
                        continue
                    cells = np.column_stack((fx[s_i:e_i], fy[s_i:e_i])).astype(np.int32)
                    pts = g.lo[None, :] + (cells.astype(float) + 0.5) * res
                    for sub_c, sub_p in _pca_split_cells(cells, pts, max_size_m, min_cells):
                        clusters.append({
                            'cells': sub_c,
                            'points': sub_p,
                            'centroid': sub_p.mean(axis=0),
                            'is_floor': False,
                        })
        return clusters

    def _extract_floor_clusters(self, g):
        """Extract uncovered floor clusters lazily (only after geometric frontiers are exhausted)."""
        if bool(getattr(g, 'pure_exploration', False)):
            return []
        res = float(g.res)
        max_size_m = float(g.s.get('fuel_cluster_max_size_m', 1.5))
        f_min = max(3, int(round((0.20 / res) ** 2)))
        uncovered = ((g.g == 0) & ~g.cover).astype('uint8')
        if not np.any(uncovered):
            return []
        clusters = []
        f_cnt, f_lbl = cv2.connectedComponents(uncovered, connectivity=8)
        for gid in range(1, f_cnt):
            xs, ys = np.nonzero(f_lbl == gid)
            if len(xs) < f_min:
                continue
            cells = np.column_stack((xs, ys)).astype(np.int32)
            pts = g.lo[None, :] + (cells.astype(float) + 0.5) * res
            for sub_c, sub_p in _pca_split_cells(cells, pts, max_size_m, f_min):
                clusters.append({
                    'cells': sub_c,
                    'points': sub_p,
                    'centroid': sub_p.mean(axis=0),
                    'is_floor': True,
                })
        return clusters

    @staticmethod
    def _batch_los_visible_multi(g, vp_pts, target_pts, view_range_m):
        """Vectorized LOS visibility from C viewpoints (Cx2) to M target points (Mx2)."""
        C = len(vp_pts)
        M = len(target_pts)
        if C == 0 or M == 0:
            return np.zeros((C, M), dtype=bool)
        cpp = _cpp_backend()
        if cpp is not None:
            eng, job_epoch = _sil_cpp.get_thread_cancel_context()
            res_vis = cpp.batch_los_visible(
                g.g, float(g.res), float(g.lo[0]), float(g.lo[1]),
                vp_pts, target_pts, view_range_m,
                engine=eng, job_epoch=job_epoch,
            )
            if res_vis is _sil_cpp.SIL_CANCELLED:
                raise PlanCancelled()
            return res_vis
        delta = target_pts[None, :, :] - vp_pts[:, None, :]
        dists = np.hypot(delta[:, :, 0], delta[:, :, 1])
        in_range = (dists <= float(view_range_m) + 1e-6) & (dists >= 0.12)
        if not np.any(in_range):
            return np.zeros((C, M), dtype=bool)
        ci, mi = np.nonzero(in_range)
        sub_delta = delta[ci, mi]
        sub_dists = dists[ci, mi]
        max_d = min(float(view_range_m), float(sub_dists.max()))
        n_steps = max(2, int(math.ceil(max_d / (float(g.res) * 0.85))))
        u = _los_u_steps(n_steps)  # shape (S,)
        vp_sel = vp_pts[ci]
        sx = vp_sel[:, 0:1] + sub_delta[:, 0:1] * u[None, :]
        sy = vp_sel[:, 1:2] + sub_delta[:, 1:2] * u[None, :]
        ix = np.floor((sx - float(g.lo[0])) / float(g.res) + 1e-9).astype(np.int32)
        iy = np.floor((sy - float(g.lo[1])) / float(g.res) + 1e-9).astype(np.int32)
        nx, ny = g.g.shape
        inside = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        vals = g.g[np.where(inside, ix, 0), np.where(inside, iy, 0)]
        clear = np.all(inside & (vals == 0), axis=1)
        out = np.zeros((C, M), dtype=bool)
        out[ci, mi] = clear
        return out

    @staticmethod
    def _batch_los_visible(g, vp_xy, target_pts, view_range_m):
        """Vectorized LOS visibility from vp_xy to target_pts (shape Mx2) through known-free g == 0."""
        M = len(target_pts)
        if M == 0:
            return np.zeros(0, dtype=bool)
        delta = target_pts - vp_xy[None, :]
        dists = np.hypot(delta[:, 0], delta[:, 1])
        in_range = (dists <= float(view_range_m) + 1e-6) & (dists >= 0.12)
        if not np.any(in_range):
            return np.zeros(M, dtype=bool)
        idx = np.nonzero(in_range)[0]
        sub_delta = delta[idx]
        sub_dists = dists[idx]
        max_d = float(sub_dists.max())
        # Step at ~0.85 * res; stop strictly before the target cell (u in (0, 1)).
        n_steps = max(2, int(math.ceil(max_d / (float(g.res) * 0.85))))
        u = _los_u_steps(n_steps)  # shape (S,)
        sx = vp_xy[0] + sub_delta[:, 0:1] * u[None, :]
        sy = vp_xy[1] + sub_delta[:, 1:2] * u[None, :]
        ix = np.floor((sx - float(g.lo[0])) / float(g.res) + 1e-9).astype(np.int32)
        iy = np.floor((sy - float(g.lo[1])) / float(g.res) + 1e-9).astype(np.int32)
        nx, ny = g.g.shape
        inside = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        vals = g.g[np.where(inside, ix, 0), np.where(inside, iy, 0)]
        clear = np.all(inside & (vals == 0), axis=1)
        out = np.zeros(M, dtype=bool)
        out[idx] = clear
        return out

    def _global_dead_unknowns(self):
        """Frontier cell IDs directly observed >=2 times yet still unknown (unobservable slivers)."""
        n = len(self.attempts)
        if self._dead_unknown_cache[0] == n:
            return self._dead_unknown_cache[1]
        counts = {}
        dead = set()
        for _, su, _ in self.attempts:
            for cid in su:
                c = counts.get(cid, 0) + 1
                counts[cid] = c
                if c >= 2:
                    dead.add(cid)
        self._dead_unknown_cache = (n, dead)
        return dead

    def _seen_sets_near(self, px, py, attempt_pts=None):
        if not self.attempts:
            return set(), set()
        seen_u = set(self._global_dead_unknowns())
        seen_g = set()
        # 1.35 m radius (1.8225 m^2) suppresses adjacent viewpoints on the same observed cluster side.
        if attempt_pts is not None and len(attempt_pts) == len(self.attempts):
            dx = attempt_pts[:, 0] - px
            dy = attempt_pts[:, 1] - py
            near_idx = np.nonzero((dx * dx + dy * dy) < 1.8225)[0]
            for idx in near_idx.tolist():
                seen_u |= self.attempts[idx][1]
                seen_g |= self.attempts[idx][2]
            return seen_u, seen_g
        for old, su, sg in self.attempts:
            ddx = px - float(old[0])
            ddy = py - float(old[1])
            if ddx * ddx + ddy * ddy < 1.8225:
                seen_u |= su
                seen_g |= sg
        return seen_u, seen_g

    def visible(self, g, cell, yaw=None):
        """Return (visible_frontier_cell_ids, visible_uncovered_floor_ids, group_ids) from cell.

        When yaw is provided, frontier visibility is restricted to the actual forward camera HFOV
        so passing a blind pocket while facing away never falsely suppresses it.
        """
        self.update(g)
        vp_xy = g.point(cell)
        view_r = float(g.s.get('view_range_m', 3.5))
        floor_r = float(g.s.get('floor_view_radius_m', 0.8))
        nx, ny = g.g.shape
        r_cells = math.ceil(view_r / float(g.res))
        x0, x1 = max(0, cell[0] - r_cells), min(nx, cell[0] + r_cells + 1)
        y0, y1 = max(0, cell[1] - r_cells), min(ny, cell[1] + r_cells + 1)
        sub_lbl = self.labels[x0:x1, y0:y1] if self.labels is not None else np.zeros((x1 - x0, y1 - y0), dtype=np.int32)
        fx, fy = np.nonzero(sub_lbl > 0)
        unknown_ids = set()
        groups = set()
        if len(fx):
            gx = fx + x0
            gy = fy + y0
            pts = np.column_stack((
                float(g.lo[0]) + (gx + 0.5) * float(g.res),
                float(g.lo[1]) + (gy + 0.5) * float(g.res),
            ))
            # Subsample if very dense for fast visit() bookkeeping.
            if len(pts) > 96:
                stride = max(1, len(pts) // 96)
                gx, gy, pts = gx[::stride], gy[::stride], pts[::stride]
            vis = self._batch_los_visible(g, vp_xy, pts, view_r)
            if yaw is not None and np.any(vis):
                half_fov = 0.5 * math.radians(float(g.s.get('camera_hfov_deg', 87.0)))
                dy = pts[:, 1] - float(vp_xy[1])
                dx = pts[:, 0] - float(vp_xy[0])
                ang = np.arctan2(dy, dx)
                diff = np.arctan2(np.sin(ang - float(yaw)), np.cos(ang - float(yaw)))
                vis = vis & (np.abs(diff) <= half_fov + 1e-6)
            if np.any(vis):
                vgx, vgy = gx[vis], gy[vis]
                unknown_ids = set((vgx * ny + vgy).tolist())
                groups = set(self.labels[vgx, vgy].tolist()) - {0}

        ground_ids = set()
        if not bool(getattr(g, 'pure_exploration', False)):
            rf = math.ceil(floor_r / float(g.res))
            fx0, fx1 = max(0, cell[0] - rf), min(nx, cell[0] + rf + 1)
            fy0, fy1 = max(0, cell[1] - rf), min(ny, cell[1] + rf + 1)
            sub_unc = (g.g[fx0:fx1, fy0:fy1] == 0) & ~g.cover[fx0:fx1, fy0:fy1]
            ux, uy = np.nonzero(sub_unc)
            if len(ux):
                ugx, ugy = ux + fx0, uy + fy0
                d2 = ((ugx - cell[0]) ** 2 + (ugy - cell[1]) ** 2) * (float(g.res) ** 2)
                keep = d2 <= floor_r * floor_r + 1e-9
                ground_ids = set((ugx[keep] * ny + ugy[keep]).tolist())
        return unknown_ids, ground_ids, groups

    def remaining_gain(self, g, cell):
        """Compatibility helper returning (unknown_ids, ground_ids, groups, scalar_gain)."""
        unknown, ground, groups = self.visible(g, cell)
        if self.attempts:
            vp_xy = g.point(cell)
            su, sg = self._seen_sets_near(float(vp_xy[0]), float(vp_xy[1]))
            unknown = unknown - su
            ground = ground - sg
        scale = (float(g.res) / 0.2) ** 2
        return unknown, ground, groups, float(len(unknown)) + float(len(ground)) * 0.32 * scale

    def best_view_yaw(self, g, cell, ref_yaw=None, hfov_deg=87.0):
        """Select optimal yaw at cell maximizing LOS-visible frontier cells inside HFOV."""
        self.update(g)
        vp_xy = g.point(cell)
        view_r = float(g.s.get('view_range_m', 3.5))
        nx, ny = g.g.shape
        r_cells = math.ceil(view_r / float(g.res))
        x0, x1 = max(0, cell[0] - r_cells), min(nx, cell[0] + r_cells + 1)
        y0, y1 = max(0, cell[1] - r_cells), min(ny, cell[1] + r_cells + 1)
        sub_lbl = self.labels[x0:x1, y0:y1] if self.labels is not None else np.zeros((x1 - x0, y1 - y0), dtype=np.int32)
        fx, fy = np.nonzero(sub_lbl > 0)
        if len(fx) == 0:
            return (float(ref_yaw) if ref_yaw is not None else 0.0), 0.0
        gx, gy = fx + x0, fy + y0
        pts = np.column_stack((
            float(g.lo[0]) + (gx + 0.5) * float(g.res),
            float(g.lo[1]) + (gy + 0.5) * float(g.res),
        ))
        if len(pts) > 96:
            stride = max(1, len(pts) // 96)
            gx, gy, pts = gx[::stride], gy[::stride], pts[::stride]
        vis = self._batch_los_visible(g, vp_xy, pts, view_r)
        if not np.any(vis):
            return (float(ref_yaw) if ref_yaw is not None else 0.0), 0.0
        su, _ = self._seen_sets_near(float(vp_xy[0]), float(vp_xy[1]))
        vgx, vgy, vpts = gx[vis], gy[vis], pts[vis]
        if su:
            ids = vgx * ny + vgy
            keep = np.array([int(cid) not in su for cid in ids], dtype=bool)
            vpts = vpts[keep]
        if len(vpts) == 0:
            return (float(ref_yaw) if ref_yaw is not None else 0.0), 0.0
        angles = np.arctan2(vpts[:, 1] - float(vp_xy[1]), vpts[:, 0] - float(vp_xy[0]))
        cnt, yaw = _best_fov_window(angles, math.radians(float(hfov_deg)))
        return float(yaw), float(cnt)

    def _get_attempt_csr(self, is_floor):
        key = (len(self.attempts), bool(is_floor))
        cached = self._attempt_csr_cache.get(key)
        if cached is not None:
            return cached
        if not self.attempts:
            val = (None, None, None, None)
            self._attempt_csr_cache[key] = val
            return val
        xy = np.ascontiguousarray([a[0] for a in self.attempts], dtype=np.float64).reshape(-1, 2)
        offsets = [0]
        flat = []
        idx_set = 2 if is_floor else 1
        for a in self.attempts:
            s = a[idx_set]
            if s:
                flat.extend(s)
            offsets.append(len(flat))
        seen_ids = np.ascontiguousarray(flat, dtype=np.int64) if flat else np.empty(0, dtype=np.int64)
        off_arr = np.ascontiguousarray(offsets, dtype=np.int32)
        dead_ids = None
        if not is_floor:
            dead = self._global_dead_unknowns()
            if dead:
                dead_ids = np.ascontiguousarray(list(dead), dtype=np.int64)
        val = (xy, seen_ids, off_arr, dead_ids)
        self._attempt_csr_cache[key] = val
        return val

    def visit(self, g, p, yaw=None):
        """Record observed frontier/ground cells near p (filtered by camera HFOV when yaw is given)."""
        cell = g.cell(p)
        unknown, ground, _ = self.visible(g, cell, yaw=yaw)
        self.attempts.append((np.asarray(p, dtype=float)[:2].copy(), unknown, ground))
        self.attempts = self.attempts[-300:]
        self._dead_unknown_cache = (-1, set())
        self._attempt_csr_cache.clear()

    def _sample_cluster_viewpoint(self, g, cluster, parent, safe, esdf_obs, p2, attempt_pts=None, cancel_event=None, max_candidates=1):
        """FUEL cylindrical stand-off sampling around a single cluster with hard ESDF filtering."""
        if cancel_event is not None and cancel_event.is_set():
            raise PlanCancelled()

        pool_key = (id(cluster), g.version, getattr(g, 'cover_version', 0))
        def distinct_candidates(candidates):
            selected = []
            for vp in candidates:
                if all(np.linalg.norm(vp['point'] - old['point']) >= 0.20 for old in selected):
                    selected.append({k: v for k, v in vp.items() if k != '_rank'})
                if len(selected) >= max_candidates:
                    break
            return selected
        if max_candidates > 1 and pool_key in self._candidate_pools:
            return distinct_candidates(self._candidate_pools[pool_key])
        view_r = float(g.s.get('view_range_m', 3.5))
        hfov_rad = math.radians(float(g.s.get('camera_hfov_deg', 87.0)))
        d_min = float(g.s.get('fuel_standoff_min_m', 1.0))
        d_max = float(g.s.get('fuel_standoff_max_m', min(2.2, 0.78 * view_r)))
        if d_max < d_min + 0.15:
            d_max = d_min + 0.30
        d_pref = 0.5 * (d_min + d_max)
        d_vp_safe = float(g.s.get('fuel_min_obs_clearance_m', 0.25))
        min_travel = float(g.s.get('fuel_min_travel_m', 0.35))
        is_floor = bool(cluster['is_floor'])

        centroid = cluster['centroid']
        all_cells = cluster['cells']
        all_pts = cluster['points']
        nx, ny = g.g.shape
        res = float(g.res)
        lo0, lo1 = float(g.lo[0]), float(g.lo[1])
        p2x, p2y = float(p2[0]), float(p2[1])
        if hasattr(g, 'bounds') and len(g.bounds) >= 4:
            b0, b1, b2, b3 = map(float, g.bounds[:4])
        else:
            b0, b1 = lo0, lo1
            b2, b3 = float(g.hi[0]), float(g.hi[1])
        d_bnd_safe = min(float(g.s.get('fuel_min_bound_clearance_m', 0.50)), 0.25 * min(b2 - b0, b3 - b1))

        # Subsample cluster targets to at most 16 representative cells for fast vectorized LOS.
        max_targets = 16
        if len(all_pts) > max_targets:
            idx = np.linspace(0, len(all_pts) - 1, max_targets, dtype=int)
            t_cells = all_cells[idx]
            t_pts = all_pts[idx]
        else:
            t_cells = all_cells
            t_pts = all_pts
        t_ids = (t_cells[:, 0].astype(np.int64) * ny + t_cells[:, 1].astype(np.int64))
        scale_factor = float(len(all_pts)) / max(1, len(t_pts))

        cpp = _cpp_backend()
        if cpp is not None:
            if hasattr(parent, 'mask'):
                reach_mask = parent.mask
            else:
                reach_mask = np.zeros((nx, ny), dtype=np.uint8)
                for cx_p, cy_p in parent:
                    if 0 <= cx_p < nx and 0 <= cy_p < ny:
                        reach_mask[cx_p, cy_p] = 1
            att_xy, att_ids, att_off, dead_ids = self._get_attempt_csr(is_floor)
            vp_params = _sil_cpp.SilViewpointParams(
                view_range_m=view_r,
                hfov_rad=hfov_rad,
                d_min=d_min,
                d_max=d_max,
                d_pref=d_pref,
                d_vp_safe=d_vp_safe,
                d_bnd_safe=d_bnd_safe,
                min_travel=min_travel,
                min_view_gain=float(g.s.get('minimum_view_gain', 0.0)),
                is_floor=1 if is_floor else 0,
            )
            eng, job_epoch = _sil_cpp.get_thread_cancel_context()
            raw_cands = cpp.sample_cluster_viewpoints(
                safe, esdf_obs, g.g, reach_mask, g.visits,
                res, lo0, lo1, (b0, b1, b2, b3), p2, centroid,
                t_cells, t_pts, len(all_pts),
                att_xy, att_ids, att_off, dead_ids,
                vp_params, max_out=64, engine=eng, job_epoch=job_epoch,
            )
            if raw_cands is _sil_cpp.SIL_CANCELLED:
                raise PlanCancelled()
            if not raw_cands:
                return None
            ordered = [
                {
                    'cell': (int(vc.cell_x), int(vc.cell_y)),
                    'point': np.array([float(vc.px), float(vc.py)], dtype=float),
                    'best_yaw': float(vc.best_yaw),
                    'gain': float(vc.gain),
                    'fov_cnt': int(vc.fov_cnt),
                    'obs_clr': float(vc.obs_clr),
                    'bound_clr': float(vc.bound_clr),
                    'standoff_m': float(vc.standoff_m),
                    'distance': float(vc.dist_eu),
                    'revisit': float(vc.revisit),
                    'is_floor': is_floor,
                }
                for vc in raw_cands
            ]
            self._candidate_pools[pool_key] = ordered
            if max_candidates <= 1:
                return dict(ordered[0])
            return distinct_candidates(ordered)

        angles_ring = np.linspace(-math.pi, math.pi, 12, endpoint=False)
        cos_a = np.cos(angles_ring)
        sin_a = np.sin(angles_ring)

        primary_radii = (
            np.array([0.45, 0.75, 1.05], dtype=float)
            if is_floor
            else np.linspace(d_min, d_max, 3)
        )
        fallback_radii = (
            np.array([0.25], dtype=float)
            if is_floor
            else np.array([0.65, 0.85], dtype=float)
        )

        def _collect_candidates(radii, obs_thr, bnd_thr):
            seen_cells = set()
            cands = []
            for r in radii:
                pxs = centroid[0] + r * cos_a
                pys = centroid[1] + r * sin_a
                ixs = np.floor((pxs - lo0) / res + 1e-9).astype(int)
                iys = np.floor((pys - lo1) / res + 1e-9).astype(int)
                for ix, iy in zip(ixs.tolist(), iys.tolist()):
                    c = (ix, iy)
                    if c in seen_cells:
                        continue
                    seen_cells.add(c)
                    if not (0 <= ix < nx and 0 <= iy < ny):
                        continue
                    if not safe[c] or c not in parent:
                        continue
                    obs_clr = float(esdf_obs[c])
                    if obs_clr < obs_thr - 1e-6:
                        continue
                    vpx = lo0 + (ix + 0.5) * res
                    vpy = lo1 + (iy + 0.5) * res
                    bnd_clr = min(vpx - b0, b2 - vpx, vpy - b1, b3 - vpy)
                    if bnd_clr < bnd_thr - 1e-6:
                        continue
                    dist_eu = math.hypot(vpx - p2x, vpy - p2y)
                    if dist_eu < min_travel:
                        continue
                    cands.append((c, obs_clr, bnd_clr, dist_eu, float(r), vpx, vpy))
            return cands

        # Separate obstacle clearance (0.25 m) and outer arena boundary headroom (0.50 m) cascade.
        raw_pairs = [
            (d_vp_safe, d_bnd_safe),
            (d_vp_safe, min(d_bnd_safe, 0.35)),
            (min(d_vp_safe, 0.15), min(d_bnd_safe, 0.25)),
            (min(d_vp_safe, 0.08), min(d_bnd_safe, 0.15)),
        ]
        thresholds = []
        for pair in raw_pairs:
            if pair not in thresholds:
                thresholds.append(pair)

        min_vis = max(2, int(math.ceil(0.20 * len(t_pts)))) if len(t_pts) >= 2 else 1
        min_view_gain = float(g.s.get('minimum_view_gain', 0.0))
        min_gain_thr = min_view_gain * (0.25 if is_floor else 1.0)
        best = None

        for radii in (primary_radii, fallback_radii):
            for obs_thr, bnd_thr in thresholds:
                cands = _collect_candidates(radii, obs_thr, bnd_thr)
                if not cands:
                    continue
                if cancel_event is not None and cancel_event.is_set():
                    raise PlanCancelled()
                vp_pts = np.array([(item[5], item[6]) for item in cands], dtype=float)
                vis_mat = self._batch_los_visible_multi(g, vp_pts, t_pts, view_r)
                ranked = []
                for idx_c, (c, obs_clr, bnd_clr, dist_eu, standoff_r, vpx, vpy) in enumerate(cands):
                    vis = vis_mat[idx_c]
                    if not np.any(vis):
                        continue
                    su, sg = self._seen_sets_near(vpx, vpy, attempt_pts=attempt_pts)
                    seen_ref = sg if is_floor else su
                    if seen_ref:
                        v_ids = t_ids[vis]
                        novel = np.array([int(cid) not in seen_ref for cid in v_ids], dtype=bool)
                        v_pts = t_pts[vis][novel]
                    else:
                        v_pts = t_pts[vis]
                    if len(v_pts) < min_vis:
                        continue
                    revisit = float(g.visits[c])
                    if revisit >= 4 and len(v_pts) < max(2, min_vis + 1):
                        continue
                    bearings = np.arctan2(v_pts[:, 1] - vpy, v_pts[:, 0] - vpx)
                    fov_cnt, best_yaw = _best_fov_window(bearings, hfov_rad)
                    if fov_cnt < min_vis:
                        continue
                    eff_gain = float(fov_cnt) * scale_factor * (0.25 if is_floor else 1.0)
                    if eff_gain < min_gain_thr - 1e-6:
                        continue
                    standoff_pen = abs(standoff_r - d_pref)
                    rank = (
                        fov_cnt,
                        round(min(obs_clr, 0.50), 2),
                        -revisit,
                        -standoff_pen,
                        -dist_eu,
                    )
                    candidate = {
                        '_rank': rank,
                        'cell': c,
                        'point': np.array([vpx, vpy], dtype=float),
                        'best_yaw': float(best_yaw),
                        'gain': float(eff_gain),
                        'fov_cnt': int(fov_cnt),
                        'obs_clr': float(obs_clr),
                        'bound_clr': float(bnd_clr),
                        'standoff_m': float(standoff_r),
                        'distance': float(dist_eu),
                        'revisit': float(revisit),
                        'is_floor': is_floor,
                    }
                    ranked.append(candidate)
                    if best is None or rank > best['_rank']:
                        best = candidate
                if best is not None:
                    ordered = sorted(ranked, key=lambda v: v['_rank'], reverse=True)
                    self._candidate_pools[pool_key] = ordered
                    if max_candidates <= 1:
                        return {k: v for k, v in best.items() if k != '_rank'}
                    return distinct_candidates(ordered)
        return None

    @staticmethod
    def _shortest_safe_paths(g, c_start, goal_cells, safe, return_prev=False, cancel_event=None):
        """Fast flat-list single-source multi-target 8-connected Dijkstra on safe mask."""
        nx, ny = safe.shape
        total = nx * ny
        origin = c_start[0] * ny + c_start[1]
        cpp = _cpp_backend()
        if cpp is not None:
            if not (0 <= origin < total) or not bool(safe[c_start[0], c_start[1]]):
                return ({}, None, origin, ny) if return_prev else {}
            goals_list = [tuple(gc) for gc in goal_cells]
            if not goals_list:
                return ({}, None, origin, ny) if return_prev else {}
            eng, job_epoch = _sil_cpp.get_thread_cancel_context()
            rc, dists_arr, prev_arr = cpp.shortest_safe_paths(
                safe, float(g.res), float(g.lo[0]) if hasattr(g, 'lo') else 0.0,
                float(g.lo[1]) if hasattr(g, 'lo') else 0.0,
                c_start, goals_list, return_prev=return_prev,
                engine=eng, job_epoch=job_epoch,
            )
            if rc == _sil_cpp.SIL_CANCELLED:
                raise PlanCancelled()
            out = {}
            for gc, d_val in zip(goals_list, dists_arr.tolist()):
                if math.isfinite(d_val):
                    out[gc] = float(d_val)
            return (out, prev_arr, origin, ny) if return_prev else out
        free = safe.ravel().tolist()
        if not (0 <= origin < total) or not free[origin]:
            return ({}, None, origin, ny) if return_prev else {}
        targets = {}
        for gc in goal_cells:
            gi = gc[0] * ny + gc[1]
            if 0 <= gi < total and free[gi]:
                targets[gi] = gc
        if not targets:
            return ({}, None, origin, ny) if return_prev else {}
        out = {}
        inf = float('inf')
        g_cost = [inf] * total
        g_cost[origin] = 0.0
        closed = bytearray(total)
        prev = [-1] * total if return_prev else None
        if origin in targets:
            out[targets[origin]] = 0.0
            if len(out) == len(targets):
                return (out, prev, origin, ny) if return_prev else out
        heap = [(0.0, origin)]
        pops = 0
        res = float(g.res)
        sqrt2 = 1.4142135623730951
        remaining = len(targets)
        while heap:
            cost, cell = heapq.heappop(heap)
            if closed[cell]:
                continue
            closed[cell] = 1
            if cell in targets:
                gc = targets[cell]
                if gc not in out:
                    out[gc] = float(cost) * res
                    if len(out) == remaining:
                        return (out, prev, origin, ny) if return_prev else out
            pops += 1
            if cancel_event is not None and (pops & 255) == 0 and cancel_event.is_set():
                raise PlanCancelled()
            x = cell // ny
            y = cell - x * ny
            up = x + 1 < nx
            dn = x > 0
            rt = y + 1 < ny
            lt = y > 0
            if up:
                nb = cell + ny
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
            if dn:
                nb = cell - ny
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
            if rt:
                nb = cell + 1
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
            if lt:
                nb = cell - 1
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
            if up and rt and free[cell + ny] and free[cell + 1]:
                nb = cell + ny + 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
            if up and lt and free[cell + ny] and free[cell - 1]:
                nb = cell + ny - 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
            if dn and rt and free[cell - ny] and free[cell + 1]:
                nb = cell - ny + 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
            if dn and lt and free[cell - ny] and free[cell - 1]:
                nb = cell - ny - 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        if return_prev:
                            prev[nb] = cell
                        heapq.heappush(heap, (alt, nb))
        return (out, prev, origin, ny) if return_prev else out

    @staticmethod
    def _shortest_safe_astar(g, c_start, c_goal, safe, cancel_event=None):
        """Fast flat-list single-target 8-connected A* on safe mask returning distance (m)."""
        if c_start == c_goal:
            return 0.0
        cpp = _cpp_backend()
        if cpp is not None:
            eng, job_epoch = _sil_cpp.get_thread_cancel_context()
            d_val = cpp.shortest_safe_astar(
                safe, float(g.res),
                float(g.lo[0]) if hasattr(g, 'lo') else 0.0,
                float(g.lo[1]) if hasattr(g, 'lo') else 0.0,
                c_start, c_goal, engine=eng, job_epoch=job_epoch,
            )
            if d_val is _sil_cpp.SIL_CANCELLED:
                raise PlanCancelled()
            return d_val
        nx, ny = safe.shape
        total = nx * ny
        free = safe.ravel().tolist()
        origin = c_start[0] * ny + c_start[1]
        goal = c_goal[0] * ny + c_goal[1]
        if not (0 <= origin < total and 0 <= goal < total) or not free[origin] or not free[goal]:
            return None
        gx, gy = c_goal
        inf = float('inf')
        g_cost = [inf] * total
        g_cost[origin] = 0.0
        closed = bytearray(total)
        heap = [(math.hypot(c_start[0] - gx, c_start[1] - gy), 0.0, origin)]
        pops = 0
        sqrt2 = 1.4142135623730951
        hypot = math.hypot
        while heap:
            _, cost, cell = heapq.heappop(heap)
            if closed[cell]:
                continue
            if cell == goal:
                return float(cost) * float(g.res)
            closed[cell] = 1
            pops += 1
            if cancel_event is not None and (pops & 255) == 0 and cancel_event.is_set():
                raise PlanCancelled()
            x = cell // ny
            y = cell - x * ny
            up = x + 1 < nx
            dn = x > 0
            rt = y + 1 < ny
            lt = y > 0
            if up:
                nb = cell + ny
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x + 1 - gx, y - gy), alt, nb))
            if dn:
                nb = cell - ny
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x - 1 - gx, y - gy), alt, nb))
            if rt:
                nb = cell + 1
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x - gx, y + 1 - gy), alt, nb))
            if lt:
                nb = cell - 1
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x - gx, y - 1 - gy), alt, nb))
            if up and rt and free[cell + ny] and free[cell + 1]:
                nb = cell + ny + 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x + 1 - gx, y + 1 - gy), alt, nb))
            if up and lt and free[cell + ny] and free[cell - 1]:
                nb = cell + ny - 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x + 1 - gx, y - 1 - gy), alt, nb))
            if dn and rt and free[cell - ny] and free[cell + 1]:
                nb = cell - ny + 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x - 1 - gx, y + 1 - gy), alt, nb))
            if dn and lt and free[cell - ny] and free[cell - 1]:
                nb = cell - ny - 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        heapq.heappush(heap, (alt + hypot(x - 1 - gx, y - 1 - gy), alt, nb))
        return None

    @staticmethod
    def _departure_from_prev(g, p2, cell, prev, origin, ny, lookahead_m=0.80):
        """Trace flat prev array from cell back to origin to extract corridor departure vector."""
        res = float(g.res)
        lo0, lo1 = float(g.lo[0]), float(g.lo[1])
        p2x, p2y = float(p2[0]), float(p2[1])
        if prev is None:
            return np.array([lo0 + (cell[0] + 0.5) * res - p2x, lo1 + (cell[1] + 0.5) * res - p2y])
        target_idx = cell[0] * ny + cell[1]
        if target_idx == origin or prev[target_idx] == -1:
            return np.array([lo0 + (cell[0] + 0.5) * res - p2x, lo1 + (cell[1] + 0.5) * res - p2y])
        chain = []
        cur = target_idx
        while cur != -1:
            chain.append(cur)
            if cur == origin:
                break
            cur = int(prev[cur])
        chain.reverse()
        if len(chain) <= 1:
            return np.array([lo0 + (cell[0] + 0.5) * res - p2x, lo1 + (cell[1] + 0.5) * res - p2y])
        chosen = chain[1]
        lim2 = lookahead_m * lookahead_m
        for idx_c in chain[1:]:
            cx = idx_c // ny
            cy = idx_c - cx * ny
            dx = lo0 + (cx + 0.5) * res - p2x
            dy = lo1 + (cy + 0.5) * res - p2y
            chosen = idx_c
            if dx * dx + dy * dy > lim2:
                break
        cx = chosen // ny
        cy = chosen - cx * ny
        cdx = lo0 + (cx + 0.5) * res - p2x
        cdy = lo1 + (cy + 0.5) * res - p2y
        if len(chain) > 2 and (cdx * cdx + cdy * cdy) < 0.04:
            chosen = chain[min(len(chain) - 1, 4)]
            cx = chosen // ny
            cy = chosen - cx * ny
            cdx = lo0 + (cx + 0.5) * res - p2x
            cdy = lo1 + (cy + 0.5) * res - p2y
        return np.array([cdx, cdy])

    @staticmethod
    def _arrival_yaw_from_prev(g, cell, prev, origin, ny, lookback_m=0.50):
        """Trace geodesic prev chain back from cell to estimate true corridor arrival tangent."""
        if prev is None:
            return None
        target_idx = cell[0] * ny + cell[1]
        if target_idx == origin or int(prev[target_idx]) == -1:
            return None
        res = float(g.res)
        lo0, lo1 = float(g.lo[0]), float(g.lo[1])
        tx = lo0 + (cell[0] + 0.5) * res
        ty = lo1 + (cell[1] + 0.5) * res
        lim2 = float(lookback_m) * float(lookback_m)
        cur = int(prev[target_idx])
        chosen = cur
        while cur != -1:
            chosen = cur
            cx = cur // ny
            cy = cur - cx * ny
            dx = tx - (lo0 + (cx + 0.5) * res)
            dy = ty - (lo1 + (cy + 0.5) * res)
            if dx * dx + dy * dy >= lim2 or cur == origin:
                break
            cur = int(prev[cur])
        cx = chosen // ny
        cy = chosen - cx * ny
        adx = tx - (lo0 + (cx + 0.5) * res)
        ady = ty - (lo1 + (cy + 0.5) * res)
        if adx * adx + ady * ady < 1e-8:
            return None
        return float(math.atan2(ady, adx))

    @staticmethod
    def _departure_direction(g, p2, cell, parent, lookahead_m=0.80):
        """Trace BFS/Dijkstra parent chain to get true corridor departure direction from p2."""
        res = float(g.res)
        lo0, lo1 = float(g.lo[0]), float(g.lo[1])
        p2x, p2y = float(p2[0]), float(p2[1])
        if not parent or cell not in parent or parent[cell] is None:
            return np.array([lo0 + (cell[0] + 0.5) * res - p2x, lo1 + (cell[1] + 0.5) * res - p2y])
        chain = []
        cur = cell
        while cur is not None:
            chain.append(cur)
            cur = parent.get(cur)
        chain.reverse()  # [start, c1, ..., cell]
        if len(chain) <= 1:
            return np.array([lo0 + (cell[0] + 0.5) * res - p2x, lo1 + (cell[1] + 0.5) * res - p2y])
        chosen = chain[1]
        for c in chain[1:]:
            dx = lo0 + (c[0] + 0.5) * res - p2x
            dy = lo1 + (c[1] + 0.5) * res - p2y
            chosen = c
            if dx * dx + dy * dy > lookahead_m * lookahead_m:
                break
        cdx = lo0 + (chosen[0] + 0.5) * res - p2x
        cdy = lo1 + (chosen[1] + 0.5) * res - p2y
        if len(chain) > 2 and (cdx * cdx + cdy * cdy) < 0.04:
            chosen = chain[min(len(chain) - 1, 4)]
            cdx = lo0 + (chosen[0] + 0.5) * res - p2x
            cdy = lo1 + (chosen[1] + 0.5) * res - p2y
        return np.array([cdx, cdy])

    @staticmethod
    def _arrival_yaw_from_prev(g, cell, prev, origin, ny, lookback_m=0.50):
        """Trace geodesic prev chain back from cell to estimate true corridor arrival tangent."""
        if prev is None:
            return None
        target_idx = cell[0] * ny + cell[1]
        if target_idx == origin or int(prev[target_idx]) == -1:
            return None
        res = float(g.res)
        lo0, lo1 = float(g.lo[0]), float(g.lo[1])
        tx = lo0 + (cell[0] + 0.5) * res
        ty = lo1 + (cell[1] + 0.5) * res
        lim2 = float(lookback_m) * float(lookback_m)
        cur = int(prev[target_idx])
        chosen = cur
        while cur != -1:
            chosen = cur
            cx = cur // ny
            cy = cur - cx * ny
            dx = tx - (lo0 + (cx + 0.5) * res)
            dy = ty - (lo1 + (cy + 0.5) * res)
            if dx * dx + dy * dy >= lim2 or cur == origin:
                break
            cur = int(prev[cur])
        cx = chosen // ny
        cy = chosen - cx * ny
        adx = tx - (lo0 + (cx + 0.5) * res)
        ady = ty - (lo1 + (cy + 0.5) * res)
        if adx * adx + ady * ady < 1e-8:
            return None
        return float(math.atan2(ady, adx))

    def _solve_open_loop_atsp(self, g, p, parent, viewpoints, safe, cancel_event=None):
        """Exact Held-Karp open-loop ATSP returning full ordered tour [vp_1, vp_2, ..., vp_K]."""
        self._tour_path_lengths = {}
        K = len(viewpoints)
        if K == 0:
            return [], 0.0
        if K == 1:
            return [viewpoints[0]], float(viewpoints[0]['distance'])

        p2 = np.asarray(p, dtype=float)[:2]
        p2x, p2y = float(p2[0]), float(p2[1])
        hdg_hint = getattr(g, 'heading_hint', None)
        yaw_hint = getattr(g, 'yaw_hint', hdg_hint)
        goal_hint = getattr(g, 'goal_hint', None)
        v_ref = max(0.25, float(g.s.get('max_vel', 0.6)))
        w_ref = max(0.35, float((g.s.get('yaw_planner') or {}).get('max_rate_rad_s', 0.85)))

        c0 = []
        tangent_yaw_only = not bool((g.s.get('yaw_planner') or {}).get('enabled', False))
        for vp in viewpoints:
            d_vec = vp.get('depart_vec')
            if d_vec is None:
                d_vec = self._departure_direction(g, p2, vp['cell'], parent, lookahead_m=0.80)
            dn = math.hypot(float(d_vec[0]), float(d_vec[1]))
            t_move = float(vp['distance']) / v_ref
            if yaw_hint is not None and not tangent_yaw_only:
                t_move = max(t_move, abs(_wrap(float(vp['best_yaw']) - float(yaw_hint))) / w_ref)
            turn_pen = 0.0
            if hdg_hint is not None and dn > 0.10:
                cos_h = max(-1.0, min(1.0, float((d_vec[0] * math.cos(hdg_hint) + d_vec[1] * math.sin(hdg_hint)) / dn)))
                depart_turn = math.acos(cos_h)
                t_move = max(t_move, depart_turn / w_ref)
                # Physically realistic deceleration + turn + B-spline restart cost for >105 deg reversals.
                turn_pen = 1.6 * (1.0 - cos_h) + (2.5 if cos_h < -0.25 else 0.0)
            if tangent_yaw_only and not vp.get('tangent_observable', True):
                # In tangent-locked yaw mode, side-blind viewpoints cannot be observed during cruise;
                # penalize by physical turn-in-place time and revisit count to prevent ping-ponging.
                align_err = float(vp.get('tangent_align_err', 0.0))
                turn_pen += (align_err / w_ref) * (1.0 + float(vp.get('revisit', 0.0)))
            hint_bias = 0.0
            if goal_hint is not None:
                vpx, vpy = float(vp['point'][0]), float(vp['point'][1])
                ghx, ghy = float(goal_hint[0]), float(goal_hint[1])
                hint_bias = 0.5 * (math.hypot(vpx - ghx, vpy - ghy) - math.hypot(p2x - ghx, p2y - ghy))
            c0.append(t_move + turn_pen + hint_bias)

        # With C++ backend active, full-resolution 5cm graph search runs in <1ms,
        # eliminating the 2x coarse-grid thin-wall bridging approximation.
        cpp = _cpp_backend()
        use_coarse = (cpp is None) and (safe.shape[0] * safe.shape[1] >= 8000)
        if use_coarse:
            nx, ny = safe.shape
            px, py = (nx + 1) // 2, (ny + 1) // 2
            padded = np.zeros((px * 2, py * 2), dtype=bool)
            padded[:nx, :ny] = safe
            coarse_safe = padded.reshape(px, 2, py, 2).any(axis=(1, 3))
            class _CoarseGrid:
                res = float(g.res) * 2.0
            coarse_g = _CoarseGrid()
        else:
            coarse_safe = safe
            coarse_g = g

        dist_m = [[0.0] * K for _ in range(K)]
        for i in range(K):
            pi = viewpoints[i]['point']
            ci = viewpoints[i]['cell']
            yi = viewpoints[i]['best_yaw']
            blocked_js = []
            for j in range(i + 1, K):
                if cancel_event is not None and cancel_event.is_set():
                    raise PlanCancelled()
                pj = viewpoints[j]['point']
                yj = viewpoints[j]['best_yaw']
                eu = math.hypot(float(pi[0] - pj[0]), float(pi[1] - pj[1]))
                if g.line(pi, pj, safe):
                    t_ij = max(eu / v_ref, abs(_wrap(yj - yi)) / w_ref)
                    dist_m[i][j] = dist_m[j][i] = t_ij
                    self._tour_path_lengths[ci, viewpoints[j]['cell']] = eu
                    self._tour_path_lengths[viewpoints[j]['cell'], ci] = eu
                else:
                    blocked_js.append(j)
            if blocked_js:
                ci_q = (ci[0] // 2, ci[1] // 2) if use_coarse else ci
                if len(blocked_js) == 1:
                    j = blocked_js[0]
                    cj = viewpoints[j]['cell']
                    cj_q = (cj[0] // 2, cj[1] // 2) if use_coarse else cj
                    yj = viewpoints[j]['best_yaw']
                    d_geo = self._shortest_safe_astar(coarse_g, ci_q, cj_q, coarse_safe, cancel_event=cancel_event)
                    d_path = d_geo if d_geo is not None else (viewpoints[i]['distance'] + viewpoints[j]['distance'])
                    t_ij = max(d_path / v_ref, abs(_wrap(yj - yi)) / w_ref)
                    dist_m[i][j] = dist_m[j][i] = t_ij
                    self._tour_path_lengths[ci, cj] = float(d_path)
                    self._tour_path_lengths[cj, ci] = float(d_path)
                else:
                    goal_cells = [((viewpoints[j]['cell'][0] // 2, viewpoints[j]['cell'][1] // 2) if use_coarse else viewpoints[j]['cell']) for j in blocked_js]
                    geo_map = self._shortest_safe_paths(coarse_g, ci_q, goal_cells, coarse_safe, return_prev=False, cancel_event=cancel_event)
                    for j, cj_q in zip(blocked_js, goal_cells):
                        cj = viewpoints[j]['cell']
                        yj = viewpoints[j]['best_yaw']
                        d_geo = geo_map.get(cj_q)
                        d_path = d_geo if d_geo is not None else (viewpoints[i]['distance'] + viewpoints[j]['distance'])
                        t_ij = max(d_path / v_ref, abs(_wrap(yj - yi)) / w_ref)
                        dist_m[i][j] = dist_m[j][i] = t_ij
                        self._tour_path_lengths[ci, cj] = float(d_path)
                        self._tour_path_lengths[cj, ci] = float(d_path)

        if cpp is not None and K <= 14:
            eng, job_epoch = _sil_cpp.get_thread_cancel_context()
            gains = [float(vp['gain']) for vp in viewpoints]
            order, best_cost = cpp.solve_held_karp_atsp(
                c0, dist_m, gains, engine=eng, job_epoch=job_epoch,
            )
            if order is _sil_cpp.SIL_CANCELLED:
                raise PlanCancelled()
            return [viewpoints[i] for i in order], float(best_cost)

        full = (1 << K) - 1
        inf = float('inf')
        dp = [[inf] * K for _ in range(1 << K)]
        prev_node = [[-1] * K for _ in range(1 << K)]
        for i in range(K):
            dp[1 << i][i] = c0[i]

        for m in range(1, full + 1):
            if cancel_event is not None and (m & 15) == 0 and cancel_event.is_set():
                raise PlanCancelled()
            row = dp[m]
            for last in range(K):
                cur = row[last]
                if not math.isfinite(cur):
                    continue
                d_row = dist_m[last]
                b = full ^ m
                while b:
                    lsb = b & -b
                    nxt = lsb.bit_length() - 1
                    b ^= lsb
                    nm = m | lsb
                    nc = cur + d_row[nxt]
                    if nc < dp[nm][nxt]:
                        dp[nm][nxt] = nc
                        prev_node[nm][nxt] = last

        best_last = min(range(K), key=lambda i: (dp[full][i], -viewpoints[i]['gain']))
        best_cost = float(dp[full][best_last])

        # Reconstruct full ordered tour from start -> ... -> best_last.
        order = []
        mask = full
        cur = best_last
        while cur != -1:
            order.append(cur)
            p_node = prev_node[mask][cur]
            mask ^= (1 << cur)
            cur = p_node
        order.reverse()
        return [viewpoints[i] for i in order], best_cost

    def _refine_local_tour(self, g, p, parent, safe, esdf_obs, clusters, tour, attempt_pts, cancel_event):
        cfg = g.s.get('local_view_refinement', {})
        if not cfg.get('enabled', False) or not tour:
            return tour, {'enabled': False}
        started = time.perf_counter()
        deadline = started + max(0.001, float(cfg.get('budget_ms', 15.0)) / 1000.0)
        owner = self
        class Budget:
            def is_set(self):
                return time.perf_counter() >= deadline or (cancel_event is not None and cancel_event.is_set())
        budget = Budget()
        info = {'enabled': True, 'applied': False, 'reason': 'BUDGET', 'edges': 0}
        try:
            count = min(3, max(1, int(cfg.get('max_frontiers', 3))), len(tour))
            per_layer = min(3, max(1, int(cfg.get('max_viewpoints_per_frontier', 3))))
            gain_ratio = float(np.clip(cfg.get('min_gain_ratio', 0.8), 0.0, 1.0))
            layers = []
            tangent_yaw_only = not bool((g.s.get('yaw_planner') or {}).get('enabled', False))
            half_fov = 0.5 * math.radians(float(g.s.get('camera_hfov_deg', 87.0)))
            for layer_idx, representative in enumerate(tour[:count]):
                if budget.is_set():
                    raise PlanCancelled()
                index = representative.get('cluster_index')
                if index is None:
                    return tour, {**info, 'reason': 'MISSING_CLUSTER'}
                candidates = owner._sample_cluster_viewpoint(
                    g, clusters[index], parent, safe, esdf_obs, p,
                    attempt_pts=attempt_pts, cancel_event=budget, max_candidates=per_layer)
                if isinstance(candidates, dict):
                    candidates = [candidates]
                layer = [representative]
                threshold = gain_ratio * float(representative['gain'])
                ref_origin = np.asarray(p, dtype=float)[:2] if layer_idx == 0 else np.asarray(tour[layer_idx - 1]['point'], dtype=float)[:2]
                for candidate in candidates or []:
                    if candidate['gain'] + 1e-9 < threshold:
                        continue
                    if any(np.linalg.norm(candidate['point'] - old['point']) < 0.20 for old in layer):
                        continue
                    if not g.line(candidate['point'], representative['point'], safe):
                        continue
                    if tangent_yaw_only and representative.get('tangent_observable', False):
                        arr_vec = np.asarray(candidate['point'], dtype=float)[:2] - ref_origin
                        if float(np.linalg.norm(arr_vec)) > 1e-6:
                            arr_yaw = math.atan2(float(arr_vec[1]), float(arr_vec[0]))
                            a_err = abs(_wrap(float(candidate['best_yaw']) - arr_yaw))
                            if a_err > half_fov + 1e-6:
                                continue
                            candidate['tangent_observable'] = True
                            candidate['tangent_align_err'] = float(a_err)
                    candidate['cluster_index'] = index
                    layer.append(candidate)
                    if len(layer) >= per_layer:
                        break
                layers.append(layer[:per_layer])
            speed = max(0.05, float(g.s.get('max_vel', 0.20)))
            yaw_rate = max(0.1, float(g.s.get('yaw_planner', {}).get('max_rate_rad_s', 0.65)))
            terminal = tour[count] if len(tour) > count else None
            bases = {id(vp): tour[i] for i, layer in enumerate(layers) for vp in layer}
            if terminal is not None:
                bases[id(terminal)] = terminal
            costs = {}
            def edge(source, destination):
                if budget.is_set():
                    raise PlanCancelled()
                key = (id(source), id(destination))
                if key in costs:
                    return costs[key]
                source_base = None if source is None else bases[id(source)]
                destination_base = bases[id(destination)]
                source_point = p if source is None else source['point']
                # Reuse global path lengths; blocked alternative edges use a safe
                # concatenation via their representatives, never Euclidean shortcuts.
                if source_base is None:
                    baseline_distance = float(destination_base['distance'])
                elif source_base['cell'] == destination_base['cell']:
                    baseline_distance = 0.0
                else:
                    baseline_distance = self._tour_path_lengths.get(
                        (source_base['cell'], destination_base['cell']), math.inf)
                representative_pair = (source is source_base and destination is destination_base)
                if representative_pair:
                    distance = baseline_distance
                elif g.line(source_point, destination['point'], safe):
                    distance = float(np.linalg.norm(np.asarray(source_point)[:2] - destination['point']))
                else:
                    source_offset = 0.0 if source is None else float(np.linalg.norm(source['point'] - source_base['point']))
                    destination_offset = float(np.linalg.norm(destination['point'] - destination_base['point']))
                    distance = source_offset + baseline_distance + destination_offset
                source_yaw = getattr(g, 'heading_hint', None) if source is None else source['best_yaw']
                angle = 0.0 if source_yaw is None else abs(_wrap(destination['best_yaw'] - source_yaw))
                departure = np.asarray(destination['point'])[:2] - np.asarray(source_point)[:2]
                turn = 0.0
                if source_yaw is not None and np.linalg.norm(departure) > 1e-6:
                    departure_angle = math.atan2(departure[1], departure[0])
                    turn = max(0.0, float(cfg.get('turn_weight_s', 0.25))) * (1.0 - math.cos(_wrap(departure_angle - source_yaw)))
                costs[key] = max(float(distance) / speed, angle / yaw_rate) + turn
                return costs[key]
            indices, cost = layered_selection(layers, edge, terminal)
            baseline = sum(edge(None if i == 0 else layers[i - 1][0], layer[0]) for i, layer in enumerate(layers))
            if terminal is not None:
                baseline += edge(layers[-1][0], terminal)
            info.update(reason='UNCHANGED', distance_model='direct_or_representative_safe_path', cost_before_s=baseline, cost_after_s=baseline,
                        candidates=[len(layer) for layer in layers],
                        edges=len(layers[0]) + sum(len(a)*len(b) for a,b in zip(layers,layers[1:]))
                              + (len(layers[-1]) if terminal is not None else 0))
            if cost + 1e-8 < baseline:
                tour = [layers[i][j] for i, j in enumerate(indices)] + tour[count:]
                info.update(applied=True, reason='IMPROVED', cost_after_s=cost)
        except PlanCancelled:
            if cancel_event is not None and cancel_event.is_set():
                raise
        except ValueError:
            info['reason'] = 'NO_CONNECTED_COMBINATION'
        info['elapsed_ms'] = (time.perf_counter() - started) * 1000.0
        return tour, info

    def choose(self, g, p, parent, cancel_event=None):
        """Select next exploration viewpoint using standard 2D FUEL + open-loop ATSP."""
        if cancel_event is not None and cancel_event.is_set():
            raise PlanCancelled()
        self.decisions += 1
        self._candidate_pools.clear()
        safe = g.safe()
        esdf_obs = self._get_esdf_obs(g)
        p2 = np.asarray(p, dtype=float)[:2]

        start_cell = g.cell(p2)
        if not g.inside(start_cell) or not safe[start_cell]:
            if hasattr(parent, 'start'):
                start_cell = parent.start
            elif isinstance(parent, dict):
                for k_c, v_p in parent.items():
                    if v_p is None:
                        start_cell = k_c
                        break

        attempt_pts = (
            np.array([a[0] for a in self.attempts], dtype=float)
            if self.attempts else None
        )

        res = float(g.res)
        primary_min = int(g.s.get('fuel_min_cluster_cells', max(8, round(0.40 / res))))
        max_size_m = float(g.s.get('fuel_cluster_max_size_m', 1.5))

        fis = self._fis_cache
        clusters, vp_dirty_bbox = fis.update_clusters(g, safe, primary_min, max_size_m)
        self.groups = len(clusters)

        # Physical viewpoint invalidation radius = view_range_m + d_max (exact max LOS + standoff support).
        view_r = float(g.s.get('view_range_m', 3.5))
        d_min = float(g.s.get('fuel_standoff_min_m', 1.0))
        d_max = float(g.s.get('fuel_standoff_max_m', min(2.2, 0.78 * view_r)))
        if d_max < d_min + 0.15:
            d_max = d_min + 0.30
        min_travel = float(g.s.get('fuel_min_travel_m', 0.35))
        vp_margin_cells = int(math.ceil((view_r + d_max) / res)) + 1
        vp_dirty_exp = (
            (vp_dirty_bbox[0] - vp_margin_cells, vp_dirty_bbox[1] + vp_margin_cells,
             vp_dirty_bbox[2] - vp_margin_cells, vp_dirty_bbox[3] + vp_margin_cells)
            if vp_dirty_bbox is not None else None
        )
        n_attempts = len(self.attempts)
        # Physical influence radius of a new observation attempt: 1.35 m seen radius + d_max + cluster span.
        att_radius2 = (1.35 + d_max + max_size_m) ** 2

        frontier_vps = []
        reused_vps = 0
        for cluster_index, cl in enumerate(clusters):
            vp = None
            cached = cl.get('vp_cache')
            if cached is not None:
                c_ordered, c_att_len, c_last_xy = cached
                dirty_geo = (vp_dirty_exp is not None and IncrementalFISCache._bbox_intersects(cl['cell_bbox'], vp_dirty_exp))
                att_changed = False
                if c_att_len != n_attempts:
                    if n_attempts < c_att_len:
                        att_changed = True
                    else:
                        cx_m, cy_m = float(cl['centroid'][0]), float(cl['centroid'][1])
                        for a_idx in range(c_att_len, n_attempts):
                            ax, ay = float(self.attempts[a_idx][0][0]), float(self.attempts[a_idx][0][1])
                            if (ax - cx_m) ** 2 + (ay - cy_m) ** 2 <= att_radius2:
                                att_changed = True
                                break
                elif n_attempts > 0 and c_last_xy is not None:
                    ax, ay = float(self.attempts[-1][0][0]), float(self.attempts[-1][0][1])
                    if abs(ax - c_last_xy[0]) > 1e-6 or abs(ay - c_last_xy[1]) > 1e-6:
                        cx_m, cy_m = float(cl['centroid'][0]), float(cl['centroid'][1])
                        if (ax - cx_m) ** 2 + (ay - cy_m) ** 2 <= att_radius2:
                            att_changed = True
                if not dirty_geo and not att_changed:
                    # Validate cached candidates against current reachability, visits, and min_travel from p2.
                    valid_ordered = []
                    stale_visit = False
                    for item in c_ordered:
                        c = item['cell']
                        if not safe[c] or c not in parent:
                            continue
                        if float(g.visits[c]) != float(item['revisit']):
                            stale_visit = True
                            break
                        d_eu = math.hypot(float(item['point'][0]) - float(p2[0]), float(item['point'][1]) - float(p2[1]))
                        if d_eu < min_travel:
                            continue
                        dup = dict(item)
                        dup['distance'] = float(d_eu)
                        valid_ordered.append(dup)
                    if not stale_visit and valid_ordered:
                        d_pref_fis = 0.5 * (d_min + d_max)
                        valid_ordered.sort(
                            key=lambda v: (
                                v['fov_cnt'],
                                round(min(v['obs_clr'], 0.50), 2),
                                -v['revisit'],
                                -abs(v['standoff_m'] - d_pref_fis),
                                -v['distance'],
                            ),
                            reverse=True,
                        )
                        pkey = (id(cl), g.version, getattr(g, 'cover_version', 0))
                        self._candidate_pools[pkey] = valid_ordered
                        vp = dict(valid_ordered[0])
                        reused_vps += 1
            if vp is None:
                vp = self._sample_cluster_viewpoint(
                    g, cl, parent, safe, esdf_obs, p2,
                    attempt_pts=attempt_pts, cancel_event=cancel_event,
                )
                pkey = (id(cl), g.version, getattr(g, 'cover_version', 0))
                if vp is not None and pkey in self._candidate_pools:
                    last_xy = (float(self.attempts[-1][0][0]), float(self.attempts[-1][0][1])) if n_attempts > 0 else None
                    cl['vp_cache'] = (self._candidate_pools[pkey], n_attempts, last_xy)
                else:
                    cl['vp_cache'] = None
            if vp is not None:
                vp['cluster_index'] = cluster_index
                frontier_vps.append(vp)
        fis.last_stats['reused_vps'] = reused_vps

        # Lazily extract and sample uncovered floor clusters ONLY when all geometric frontiers are exhausted.
        floor_vps = []
        if not frontier_vps and not bool(getattr(g, 'pure_exploration', False)):
            floor_clusters = self._extract_floor_clusters(g)
            clusters = clusters + floor_clusters
            for offset, cl in enumerate(floor_clusters):
                cluster_index = len(clusters) - len(floor_clusters) + offset
                vp = self._sample_cluster_viewpoint(
                    g, cl, parent, safe, esdf_obs, p2,
                    attempt_pts=attempt_pts, cancel_event=cancel_event,
                )
                if vp is not None:
                    vp['cluster_index'] = cluster_index
                    floor_vps.append(vp)

        raw_pool = frontier_vps if frontier_vps else floor_vps

        pool = []
        tangent_yaw_only = not bool((g.s.get('yaw_planner') or {}).get('enabled', False))
        half_fov = 0.5 * math.radians(float(g.s.get('camera_hfov_deg', 87.0)))
        if raw_pool:
            # In tangent-locked yaw mode, evaluate each cluster's candidate pool against its true
            # geodesic arrival tangent so the forward camera actually observes the frontier on arrival.
            goal_cells = [vp['cell'] for vp in raw_pool]
            cluster_alt_pools = {}
            if tangent_yaw_only:
                seen_goal_set = set(goal_cells)
                for vp in raw_pool:
                    c_idx = vp.get('cluster_index')
                    if c_idx is None or c_idx >= len(clusters):
                        continue
                    pkey = (id(clusters[c_idx]), g.version, getattr(g, 'cover_version', 0))
                    alts = self._candidate_pools.get(pkey)
                    if alts and len(alts) > 1:
                        cluster_alt_pools[c_idx] = alts
                        for alt in alts:
                            ac = alt['cell']
                            if ac not in seen_goal_set:
                                seen_goal_set.add(ac)
                                goal_cells.append(ac)

            geo_dists, prev, origin, ny = self._shortest_safe_paths(
                g, start_cell, goal_cells, safe,
                return_prev=True, cancel_event=cancel_event,
            )
            for vp in raw_pool:
                chosen_vp = vp
                if tangent_yaw_only:
                    c_idx = vp.get('cluster_index')
                    alts = cluster_alt_pools.get(c_idx)
                    if alts:
                        best_aligned = None
                        for alt in alts:
                            if alt['cell'] not in geo_dists:
                                continue
                            ay = self._arrival_yaw_from_prev(g, alt['cell'], prev, origin, ny, lookback_m=0.50)
                            if ay is None:
                                continue
                            a_err = abs(_wrap(float(alt['best_yaw']) - ay))
                            if a_err <= half_fov + 1e-6:
                                best_aligned = {k: v for k, v in alt.items() if k != '_rank'}
                                best_aligned['cluster_index'] = c_idx
                                best_aligned['tangent_observable'] = True
                                best_aligned['tangent_align_err'] = float(a_err)
                                break
                        if best_aligned is not None:
                            chosen_vp = best_aligned

                gd = geo_dists.get(chosen_vp['cell'])
                if gd is None:
                    continue
                chosen_vp['distance'] = float(gd)
                chosen_vp['depart_vec'] = self._departure_from_prev(
                    g, p2, chosen_vp['cell'], prev, origin, ny, lookahead_m=0.80,
                )
                if tangent_yaw_only and 'tangent_observable' not in chosen_vp:
                    ay = self._arrival_yaw_from_prev(g, chosen_vp['cell'], prev, origin, ny, lookback_m=0.50)
                    if ay is None:
                        chosen_vp['tangent_observable'] = True
                        chosen_vp['tangent_align_err'] = 0.0
                    else:
                        a_err = abs(_wrap(float(chosen_vp['best_yaw']) - ay))
                        chosen_vp['tangent_observable'] = bool(a_err <= half_fov + 1e-6)
                        chosen_vp['tangent_align_err'] = float(a_err)
                pool.append(chosen_vp)

        # Deduplicate viewpoints that land within 0.40 m of a higher-gain viewpoint.
        max_nodes = max(3, int(g.s.get('atsp_max_nodes', 6)))
        if tangent_yaw_only:
            pool.sort(
                key=lambda v: (
                    1 if v.get('tangent_observable', True) else 0,
                    v['gain'] / (1.0 + 0.45 * v['distance'] + (0.0 if v.get('tangent_observable', True) else float(v.get('revisit', 0.0)))),
                    v['obs_clr'],
                ),
                reverse=True,
            )
        else:
            pool.sort(key=lambda v: (v['gain'] / (1.0 + 0.45 * v['distance']), v['obs_clr']), reverse=True)
        selected_vps = []
        for vp in pool:
            vx, vy = float(vp['point'][0]), float(vp['point'][1])
            if all((vx - float(o['point'][0])) ** 2 + (vy - float(o['point'][1])) ** 2 > 0.16 for o in selected_vps):
                selected_vps.append(vp)
            if len(selected_vps) >= max_nodes:
                break

        if not selected_vps:
            self.selected = None
            self.selected_yaw = None
            self.selected_tour = []
            self.status = {
                'method': 'fuel_2d_standoff_atsp',
                'frontier_groups': self.groups,
                'clusters': len(clusters),
                'candidates': 0,
                'shortlist': 0,
                'decisions': self.decisions,
                'selected': None,
                'selected_yaw': None,
                'gain': 0.0,
                'travel_distance_m': 0.0,
                'tour_mode': 'exhausted',
                'tour_nodes': 0,
                'tour_cost_m': None,
            }
            return None

        ordered_tour, tour_cost = self._solve_open_loop_atsp(
            g, p, parent, selected_vps, safe, cancel_event=cancel_event
        )
        ordered_tour, refinement = self._refine_local_tour(
            g, p2, parent, safe, esdf_obs, clusters, ordered_tour, attempt_pts, cancel_event)
        chosen = ordered_tour[0]
        self.selected_tour = ordered_tour
        self.selected = chosen['point'].tolist()
        self.selected_yaw = float(chosen['best_yaw'])
        self.status = {
            'method': 'fuel_2d_standoff_atsp',
            'frontier_groups': self.groups,
            'clusters': len(clusters),
            'candidates': len(pool),
            'shortlist': len(selected_vps),
            'decisions': self.decisions,
            'selected': self.selected,
            'selected_yaw': self.selected_yaw,
            'selected_obs_clr_m': round(float(chosen['obs_clr']), 3),
            'selected_bound_clr_m': round(float(chosen.get('bound_clr', chosen['obs_clr'])), 3),
            'selected_standoff_m': round(float(chosen['standoff_m']), 3),
            'gain': float(chosen['gain']),
            'travel_distance_m': float(chosen['distance']),
            'tour_mode': 'fuel_atsp' if len(ordered_tour) >= 2 else 'single_cluster',
            'tour_nodes': len(ordered_tour),
            'tour_cost_m': round(float(tour_cost), 3),
            'local_refinement': refinement,
            'fis_stats': dict(fis.last_stats),
        }
        return chosen['cell']
