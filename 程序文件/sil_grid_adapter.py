"""Adapter bridging real-flight EGO ObservedGrid + GroundViews to SIL Grid API.

Implements v1.2 contracts:
- Fix-1: Exact edge-to-edge unknown dilation matching ObservedGrid.safe_mask(max(body, 0.20)),
  with ZERO double-inflation of already-inflated EGO obstacle cells ('#').
- Fix-4: Explicit world-center coordinate conversion between:
    * ObservedGrid: rows[row=y][col=x], origin=[ox, oy]
    * RealFlightSilGrid: g[ix, iy], lo=bounds[:2]
    * GroundViews.covered: world-origin integer keys (kx, ky)
- Fix-11: Pure-exploration ground-cover neutralization & start-edge escape when
  ObservedGrid.safe(p) exact disk passes while conservative cell-edge mask rejects.
"""
from collections import deque
from copy import deepcopy
from functools import lru_cache
import heapq
import math
import cv2
import numpy as np

from sil_core_loader import FrontierPolicy, PlanCancelled, hull_free

try:
    import sil_cpp_runtime as _sil_cpp
except ImportError:
    _sil_cpp = None


@lru_cache(maxsize=8)
def _grid_cell_coords(nx, ny):
    return [(i // ny, i % ny) for i in range(nx * ny)]


class ReachableRegion:
    """Fast O(1) connected-component membership wrapper with lazy BFS parent dict."""

    def __init__(self, start, mask, safe):
        self.start = (int(start[0]), int(start[1]))
        self.mask = mask
        self._safe = safe
        self._parent = None

    def __bool__(self):
        nx, ny = self.mask.shape
        x, y = self.start
        return bool(0 <= x < nx and 0 <= y < ny and self.mask[x, y])

    def __contains__(self, cell):
        if not isinstance(cell, tuple) or len(cell) != 2:
            return False
        x, y = int(cell[0]), int(cell[1])
        nx, ny = self.mask.shape
        return 0 <= x < nx and 0 <= y < ny and bool(self.mask[x, y])

    def __len__(self):
        return int(np.count_nonzero(self.mask))

    def __iter__(self):
        xs, ys = np.nonzero(self.mask)
        return zip(xs.tolist(), ys.tolist())

    def _ensure_parent(self):
        if self._parent is not None:
            return self._parent
        nx, ny = self.mask.shape
        total = nx * ny
        origin = self.start[0] * ny + self.start[1]
        if not bool(self):
            self._parent = {}
            return self._parent
        free = self._safe.ravel().tolist()
        previous = [-2] * total
        previous[origin] = -1
        q = deque([origin])
        order = [origin]
        while q:
            c = q.popleft()
            y = c % ny
            for nb in (c + ny, c - ny, c + 1 if y + 1 < ny else -1, c - 1 if y else -1):
                if 0 <= nb < total and free[nb] and previous[nb] == -2:
                    previous[nb] = c
                    q.append(nb)
                    order.append(nb)
        coords = _grid_cell_coords(nx, ny)
        self._parent = {coords[i]: (None if previous[i] == -1 else coords[previous[i]]) for i in order}
        return self._parent

    def __getitem__(self, key):
        return self._ensure_parent()[key]

    def get(self, key, default=None):
        return self._ensure_parent().get(key, default)

    def items(self):
        return self._ensure_parent().items()

    def keys(self):
        return self._ensure_parent().keys()

    def values(self):
        return self._ensure_parent().values()


def _unknown_edge_kernel(res, eff_body):
    """Exact cell-edge to cell-edge distance kernel matching ObservedGrid.safe_mask."""
    n = math.ceil(float(eff_body) / float(res)) + 1
    offsets = []
    lim2 = float(eff_body) ** 2 + 1e-12
    for dx in range(-n, n + 1):
        for dy in range(-n, n + 1):
            d2 = (max(0, abs(dx) - 1) * res) ** 2 + (max(0, abs(dy) - 1) * res) ** 2
            if d2 <= lim2:
                offsets.append((dx, dy))
    return n, offsets


def route_view_targets(route, viewpoints, resolution=0.05):
    """Attach only viewpoints actually reached by this polyline, in route order."""
    points = np.asarray(route, dtype=float)[:, :2]
    if len(points) < 2:
        return []
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    result = []
    previous_s = -1e-9
    for vp in viewpoints:
        p = np.asarray(vp['point'], dtype=float)[:2]
        best = None
        for i, length in enumerate(lengths):
            if length < 1e-9:
                continue
            delta = points[i + 1] - points[i]
            u = float(np.clip(np.dot(p - points[i], delta) / (length * length), 0.0, 1.0))
            distance = float(np.linalg.norm(p - points[i] - u * delta))
            arc_s = float(cumulative[i] + u * length)
            if arc_s >= previous_s and (best is None or distance < best[0]):
                best = distance, arc_s
        if best is None or best[0] > max(0.075, 1.5 * resolution):
            continue
        previous_s = best[1]
        result.append({'point': p.tolist(), 'yaw': float(vp['best_yaw']),
                       'route_s': best[1], 'gain': float(vp.get('gain', 0.0)),
                       'cluster_index': vp.get('cluster_index')})
    return result


class RealFlightSilGrid:
    """SIL-compatible 2D grid backed by real-flight EGO 3D probabilistic slices."""

    def __init__(self, settings, height, body_radius=0.20, *, bounds=None, res=0.05):
        self.s = deepcopy(settings)
        self.res = float(self.s.get('resolution', res))
        b = self.s.get('bounds_m', self.s.get('bounds', bounds if bounds is not None else [-2.0, -2.0, 2.0, 2.0]))
        self.bounds = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
        self.lo = np.array(self.bounds[:2], dtype=float)
        self.hi = np.array(self.bounds[2:], dtype=float)
        self.n = np.maximum(1, np.ceil((self.hi - self.lo) / self.res - 1e-9).astype(int))
        # g semantics: -1 unknown ('?'), 0 observed free ('.'), 1 EGO-inflated obstacle ('#')
        self.g = np.full(tuple(self.n), -1, dtype=np.int8)
        self.cover = np.zeros(tuple(self.n), dtype=bool)
        self.visits = np.zeros(tuple(self.n), dtype=np.int16)
        self.height = float(height)
        self.body = float(body_radius)
        self.eff_unknown_body = max(self.body, 0.20)
        self.frames = 0
        self.version = 0
        self.cover_version = 0
        self.source_stamp = 0.0
        self.source_revision = ''
        self.pure_exploration = bool(self.s.get('pure_exploration_mode', False))

        self._safe_ver = -1
        self._safe_cache = None
        self._esdf_obs_ver = -1
        self._esdf_obs_cache = None
        self._sdf_ver = -1
        self._sdf_cache = None
        self._obs_origin = None
        self._obs_shape = None  # (w, h)
        self._obs_safe_mask_in_sil = None  # Optional exact mask from ObservedGrid

        # Precompute strict bounds mask: every cell center must lie inside bounds_m.
        ix = np.arange(self.n[0], dtype=float)
        iy = np.arange(self.n[1], dtype=float)
        cx = self.lo[0] + (ix + 0.5) * self.res
        cy = self.lo[1] + (iy + 0.5) * self.res
        in_x = (cx >= self.bounds[0] - 1e-9) & (cx <= self.bounds[2] + 1e-9)
        in_y = (cy >= self.bounds[1] - 1e-9) & (cy <= self.bounds[3] + 1e-9)
        self.inside_bounds_mask = np.outer(in_x, in_y)

        self.policy = FrontierPolicy()
        self.goal_hint = None
        self.heading_hint = None
        self._target_approach_history = []
        self._last_target_approach = None
        self.view_targets = []

    def cell(self, p):
        return tuple(np.floor((np.asarray(p, dtype=float)[:2] - self.lo) / self.res + 1e-9).astype(int))

    def point(self, c):
        return self.lo + (np.asarray(c, dtype=float) + 0.5) * self.res

    def inside(self, c):
        return 0 <= c[0] < self.n[0] and 0 <= c[1] < self.n[1]

    def set_pure_exploration(self, enabled):
        flag = bool(enabled)
        if flag != self.pure_exploration:
            self.pure_exploration = flag
            self.s['pure_exploration_mode'] = flag
            if flag:
                # Fix-11: Neutralize uncovered-ground gain in pure exploration mode
                # by marking known-free cells as covered so FrontierPolicy chases
                # pure geometric unknown frontiers without stalling on camera cover.
                free_mask = (self.g == 0)
                if np.any(free_mask & ~self.cover):
                    self.cover[free_mask] = True
                    self.cover_version += 1

    def sync_from_observed_grid(self, obs_grid):
        """Sync EGO ObservedGrid ([row=y, col=x], origin) into SIL Grid ([ix, iy], lo).

        Fix-4: Explicit world-center coordinate conversion with zero transpose or
        half-cell drift.
        """
        r_obs = float(obs_grid.r)
        if abs(r_obs - self.res) > 1e-6:
            raise ValueError(f'ObservedGrid resolution {r_obs} != SIL Grid resolution {self.res}')
        ox, oy = float(obs_grid.origin[0]), float(obs_grid.origin[1])
        w_obs, h_obs = int(obs_grid.w), int(obs_grid.h)

        # Compute exact world centers of SIL grid cells and map to ObservedGrid (col=x, row=y).
        wx = self.lo[0] + (np.arange(self.n[0], dtype=float) + 0.5) * self.res
        wy = self.lo[1] + (np.arange(self.n[1], dtype=float) + 0.5) * self.res
        col_x = np.floor((wx - ox) / r_obs + 1e-8).astype(int)
        row_y = np.floor((wy - oy) / r_obs + 1e-8).astype(int)
        valid_x = (col_x >= 0) & (col_x < w_obs)
        valid_y = (row_y >= 0) & (row_y < h_obs)

        new_rev = str(obs_grid.revision)
        rev_changed = bool(self.source_revision and new_rev != self.source_revision)
        if rev_changed:
            new_g = np.full(tuple(self.n), -1, dtype=np.int8)
            self.cover[:] = False
            self.visits[:] = 0
            self.cover_version += 1
        else:
            # Persist previously observed cells outside EGO's +-5 m sliding export window.
            new_g = self.g.copy()

        full_cover = bool(np.all(valid_x) and np.all(valid_y))
        obs_safe_in_sil = np.zeros(tuple(self.n), dtype=bool) if full_cover else None
        if np.any(valid_x) and np.any(valid_y):
            ix_idx = np.nonzero(valid_x)[0]
            iy_idx = np.nonzero(valid_y)[0]
            cx_idx = col_x[valid_x]
            ry_idx = row_y[valid_y]
            # ObservedGrid arrays are indexed [row=y, col=x]; transpose to [ix, iy].
            sub_free = obs_grid.free[np.ix_(ry_idx, cx_idx)].T
            sub_unk = obs_grid.unknown[np.ix_(ry_idx, cx_idx)].T
            sub_g = np.where(sub_free, 0, np.where(sub_unk, -1, 1)).astype(np.int8)
            new_g[np.ix_(ix_idx, iy_idx)] = sub_g

            if full_cover:
                # Fix-1: Pull exact ObservedGrid.safe_mask(eff_unknown_body) directly when
                # ObservedGrid covers the full search arena.
                obs_sm = obs_grid.safe_mask(self.eff_unknown_body)
                obs_safe_in_sil[np.ix_(ix_idx, iy_idx)] = obs_sm[np.ix_(ry_idx, cx_idx)].T

        changed = rev_changed or bool(np.any(new_g != self.g))
        if obs_safe_in_sil is None:
            safe_changed = (self._obs_safe_mask_in_sil is not None) or changed
        else:
            safe_changed = (
                self._obs_safe_mask_in_sil is None
                or bool(np.any(obs_safe_in_sil != self._obs_safe_mask_in_sil))
            )
        self.g = new_g
        self._obs_origin = (ox, oy)
        self._obs_shape = (w_obs, h_obs)
        self._obs_safe_mask_in_sil = obs_safe_in_sil
        self.source_stamp = float(obs_grid.stamp)
        self.source_revision = new_rev
        self.frames += 1

        if self.pure_exploration:
            free_mask = (self.g == 0)
            if np.any(free_mask & ~self.cover):
                self.cover[free_mask] = True
                self.cover_version += 1

        if changed or safe_changed:
            self.version += 1
        return changed

    def sync_cover_from_ground_views(self, covered_keys, cell_size=None):
        """Sync GroundViews.covered world-origin integer keys (kx, ky) into self.cover[ix, iy].

        Fix-4: Key (kx, ky) has world center ((kx + 0.5)*cell_size, (ky + 0.5)*cell_size).
        Fix-11: In pure_exploration mode, known-free cells are marked covered automatically.
        """
        if self.pure_exploration:
            free_mask = (self.g == 0)
            new_mask = free_mask & ~self.cover
            if np.any(new_mask):
                self.cover[new_mask] = True
                self.cover_version += 1
                return True
            return False

        if not covered_keys:
            return False
        cs = self.res if cell_size is None else float(cell_size)
        arr = np.asarray(list(covered_keys), dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            return False
        wx = (arr[:, 0] + 0.5) * cs
        wy = (arr[:, 1] + 0.5) * cs
        ix = np.floor((wx - self.lo[0]) / self.res + 1e-8).astype(int)
        iy = np.floor((wy - self.lo[1]) / self.res + 1e-8).astype(int)
        valid = (
            (ix >= 0) & (ix < self.n[0])
            & (iy >= 0) & (iy < self.n[1])
        )
        if not np.any(valid):
            return False
        ix, iy = ix[valid], iy[valid]
        eligible = (self.g[ix, iy] == 0) & ~self.cover[ix, iy]
        if np.any(eligible):
            self.cover[ix[eligible], iy[eligible]] = True
            self.cover_version += 1
            return True
        return False

    def overlay_near_obstacles(self, points_xy, inflation_m):
        """Overlay transient near-depth obstacle points onto a planning snapshot."""
        if not points_xy:
            return
        pts = np.asarray(points_xy, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 2:
            return
        rad = float(inflation_m)
        r_cells = max(1, math.ceil(rad / self.res))
        changed = False
        for pt in pts:
            if not np.all(np.isfinite(pt[:2])):
                continue
            cx, cy = self.cell(pt[:2])
            x0, x1 = max(0, cx - r_cells), min(self.n[0], cx + r_cells + 1)
            y0, y1 = max(0, cy - r_cells), min(self.n[1], cy + r_cells + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            xx, yy = np.mgrid[x0:x1, y0:y1]
            wx = self.lo[0] + (xx + 0.5) * self.res
            wy = self.lo[1] + (yy + 0.5) * self.res
            hit = ((wx - pt[0]) ** 2 + (wy - pt[1]) ** 2) <= rad ** 2 + 1e-12
            if np.any(hit):
                self.g[xx[hit], yy[hit]] = 1
                if self._obs_safe_mask_in_sil is not None:
                    self._obs_safe_mask_in_sil[xx[hit], yy[hit]] = False
                changed = True
        if changed:
            self.version += 1

    def safe(self):
        """Fix-1: Exact ObservedGrid.safe_mask(max(body, 0.20)) semantics, no double inflation."""
        if self._safe_ver == self.version and self._safe_cache is not None:
            return self._safe_cache

        if self._obs_safe_mask_in_sil is not None:
            result = self._obs_safe_mask_in_sil & (self.g == 0) & self.inside_bounds_mask
        else:
            # Standalone computation (e.g. reconstructed inside spawn worker from g):
            # - EGO obstacles (g == 1) are ALREADY inflated -> DO NOT dilate again.
            # - Unknown cells (g == -1) are dilated with exact cell-edge distance kernel
            #   with unknown padding outside the grid boundary.
            nx, ny = self.g.shape
            n, offsets = _unknown_edge_kernel(self.res, self.eff_unknown_body)
            unknown = np.pad(self.g == -1, n, constant_values=True)
            mask = (self.g == 0) & self.inside_bounds_mask
            for dx, dy in offsets:
                mask &= ~unknown[n + dx:n + dx + nx, n + dy:n + dy + ny]
            result = mask

        result = np.ascontiguousarray(result, dtype=bool)
        result.setflags(write=False)
        self._safe_cache = result
        self._safe_ver = self.version
        return result

    def esdf_obs(self):
        """Cached 2D ESDF (meters) and gradient (gx, gy) wrt REAL obstacles (g == 1) + arena bounds.

        Decoupled from unknown space (g == -1) so viewpoint hard-filtering and ESDF-weighted A*
        penalize physical wall/obstacle proximity without being repelled by unknown frontiers.
        """
        if self._esdf_obs_ver == self.version and self._esdf_obs_cache is not None:
            return self._esdf_obs_cache
        obs_free_u8 = ((self.g != 1) & self.inside_bounds_mask).astype('uint8')
        # Pad 1-cell obstacle border so arena bounds (bounds_m) act as physical walls at 0 m.
        padded = np.pad(obs_free_u8, 1, mode='constant', constant_values=0)
        d_in = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32) * np.float32(self.res)
        if bool((obs_free_u8 == 0).any()):
            d_out = cv2.distanceTransform(1 - obs_free_u8, cv2.DIST_L2, 5).astype(np.float32) * np.float32(self.res)
        else:
            d_out = np.zeros_like(d_in)
        esdf = (d_in - d_out).astype(np.float32)
        gx, gy = np.gradient(esdf, float(self.res))
        gx = gx.astype(np.float32)
        gy = gy.astype(np.float32)
        esdf.setflags(write=False)
        gx.setflags(write=False)
        gy.setflags(write=False)
        self._esdf_obs_cache = (esdf, gx, gy)
        self._esdf_obs_ver = self.version
        return self._esdf_obs_cache

    def sdf(self):
        """Cached 2D signed clearance field (meters) and spatial gradient (gx, gy) wrt safe()."""
        if self._sdf_ver == self.version and self._sdf_cache is not None:
            return self._sdf_cache
        safe_u8 = self.safe().astype('uint8')
        has_safe = bool(safe_u8.any())
        has_obs = bool((safe_u8 == 0).any())
        if has_safe and has_obs:
            d_in = cv2.distanceTransform(safe_u8, cv2.DIST_L2, 5).astype(np.float32) * np.float32(self.res)
            d_out = cv2.distanceTransform(1 - safe_u8, cv2.DIST_L2, 5).astype(np.float32) * np.float32(self.res)
            sdf = d_in - d_out
        elif has_safe:
            sdf = np.full(safe_u8.shape, 10.0, dtype=np.float32)
        else:
            sdf = np.full(safe_u8.shape, -10.0, dtype=np.float32)
        gx, gy = np.gradient(sdf, float(self.res))
        gx = gx.astype(np.float32)
        gy = gy.astype(np.float32)
        sdf.setflags(write=False)
        gx.setflags(write=False)
        gy.setflags(write=False)
        self._sdf_cache = (sdf, gx, gy)
        self._sdf_ver = self.version
        return self._sdf_cache

    def free_line(self, a, b):
        """Check whether all cells along segment a->b are physically known free (g == 0)."""
        a = np.asarray(a, dtype=float)[:2]
        b = np.asarray(b, dtype=float)[:2]
        dist = float(np.linalg.norm(b - a))
        steps = max(2, int(math.ceil(dist / (self.res * 0.5))) + 1)
        for u in np.linspace(0.0, 1.0, steps):
            c = self.cell(a + (b - a) * u)
            if not self.inside(c) or self.g[c] != 0:
                return False
        return True

    def nearest_safe(self, p, max_dist=0.12, *, obs_grid=None):
        """Find nearby safe cell when aircraft grazes safe_mask edge by 1-2 cells (Fix-11).

        If obs_grid is supplied, requires exact ObservedGrid.safe(p) (true circular body
        clearance) or free-line safety to authorize escape.
        """
        safe = self.safe()
        p2 = np.asarray(p, dtype=float)[:2]
        start = self.cell(p2)
        if not self.inside(start) or self.g[start] != 0 or safe[start]:
            return None
        if obs_grid is not None and not obs_grid.safe(p2, self.eff_unknown_body):
            return None
        r = max(1, math.ceil(float(max_dist) / self.res))
        best = None
        best_d = float('inf')
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                c = (start[0] + dx, start[1] + dy)
                if not self.inside(c) or not safe[c]:
                    continue
                pt = self.point(c)
                d = float(np.linalg.norm(pt - p2))
                if d <= max_dist + 1e-9 and d < best_d and self.free_line(p2, pt):
                    if obs_grid is not None and not obs_grid.line(p2, pt):
                        continue
                    best_d = d
                    best = pt
        return best

    def find_inflation_band_escape(self, p, max_dist=0.55):
        """Opt-in HITL backoff helper when the aircraft drifts 1-3 cells into g == 1 inflation band."""
        p2 = np.asarray(p, dtype=float)[:2]
        start = self.cell(p2)
        if not self.inside(start) or self.g[start] != 1:
            return None
        safe = self.safe()
        if safe[start]:
            return None
        clr_px = cv2.distanceTransform(safe.astype('uint8'), cv2.DIST_L2, 3)
        r = max(1, math.ceil(float(max_dist) / self.res))
        cands = []
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                c = (start[0] + dx, start[1] + dy)
                if not self.inside(c) or not safe[c]:
                    continue
                pt = self.point(c)
                d = float(np.linalg.norm(pt - p2))
                if d > float(max_dist) + 1e-9:
                    continue
                steps = max(2, int(math.ceil(d / (self.res * 0.5))) + 1)
                ok = True
                for u in np.linspace(0.0, 1.0, steps):
                    sc = self.cell(p2 + (pt - p2) * u)
                    if not self.inside(sc) or self.g[sc] == -1:
                        ok = False
                        break
                if ok:
                    cands.append((d, float(clr_px[c]) * self.res, pt))
        if not cands:
            return None
        d_min = min(item[0] for item in cands)
        deep = [item for item in cands if item[0] <= min(float(max_dist), d_min + 0.15) and item[1] >= 0.10]
        pool = deep if deep else cands
        best = min(pool, key=lambda item: (item[0], -item[1]))
        return best[2].copy()

    def line(self, a, b, safe=None):
        safe = self.safe() if safe is None else safe
        a = np.asarray(a, dtype=float)[:2]
        b = np.asarray(b, dtype=float)[:2]
        return hull_free(np.array([a, b]), self, safe)

    def routes(self, p, cancel_event=None):
        if cancel_event is not None and cancel_event.is_set():
            raise PlanCancelled()
        safe = self.safe()
        start = self.cell(p)
        if not self.inside(start) or not safe[start]:
            return {}, safe
        if self.s.get('route_search') == 'dijkstra':
            return self.clearance_routes(start, safe, cancel_event=cancel_event), safe
        _, labels = cv2.connectedComponents(safe.astype('uint8'), connectivity=4)
        lbl = int(labels[start])
        if lbl == 0:
            return {}, safe
        mask = (labels == lbl)
        mask.setflags(write=False)
        return ReachableRegion(start, mask, safe), safe

    def clearance_routes(self, start, safe, cancel_event=None):
        nx, ny = safe.shape
        free = safe.ravel().tolist()
        esdf_obs = self.esdf_obs()[0].ravel()
        margin_m = float(self.s.get('astar_esdf_margin_m', 0.25))
        inv_res = 1.0 / float(self.res)
        penalty = (0.18 * np.maximum(0.0, (margin_m - esdf_obs) * inv_res)).tolist()
        origin = start[0] * ny + start[1]
        costs = {origin: 0.0}
        previous = {origin: None}
        settled = {}
        heap = [(0.0, origin)]
        pops = 0
        while heap:
            pops += 1
            if cancel_event is not None and pops % 256 == 0 and cancel_event.is_set():
                raise PlanCancelled()
            cost, cell = heapq.heappop(heap)
            if cost != costs[cell]:
                continue
            x, y = divmod(cell, ny)
            settled[x, y] = previous[cell]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                a, b = x + dx, y + dy
                if not (0 <= a < nx and 0 <= b < ny):
                    continue
                dest = a * ny + b
                if not free[dest] or (dx and dy and not (free[a * ny + y] and free[x * ny + b])):
                    continue
                alt = cost + (math.sqrt(2.0) if dx and dy else 1.0) + penalty[dest]
                if alt < costs.get(dest, math.inf):
                    costs[dest] = alt
                    previous[dest] = (x, y)
                    heapq.heappush(heap, (alt, dest))
        return settled

    def clearance_astar(self, start, dest, safe, cancel_event=None):
        if cancel_event is not None and cancel_event.is_set():
            raise PlanCancelled()
        if start == dest:
            return [self.point(dest)]
        cpp = None if _sil_cpp is None else _sil_cpp.get_backend()
        if cpp is not None:
            eng, job_epoch = _sil_cpp.get_thread_cancel_context()
            esdf_obs_2d = self.esdf_obs()[0]
            margin_m = float(self.s.get('astar_esdf_margin_m', 0.25))
            cells_xy = cpp.clearance_astar(
                safe, esdf_obs_2d, float(self.res), float(self.lo[0]), float(self.lo[1]),
                start, dest, margin_m, penalty_weight=0.22,
                engine=eng, job_epoch=job_epoch,
            )
            if cells_xy is _sil_cpp.SIL_CANCELLED:
                raise PlanCancelled()
            if cells_xy is None:
                return None
            pts_xy = self.lo[None, :] + (cells_xy.astype(float) + 0.5) * float(self.res)
            return [pts_xy[k] for k in range(len(pts_xy))]
        nx, ny = safe.shape
        total = nx * ny
        free = safe.ravel().tolist()
        esdf_obs = self.esdf_obs()[0].ravel()
        margin_m = float(self.s.get('astar_esdf_margin_m', 0.25))
        inv_res = 1.0 / float(self.res)
        penalty = (0.22 * np.maximum(0.0, (margin_m - esdf_obs) * inv_res)).tolist()
        origin = start[0] * ny + start[1]
        goal = dest[0] * ny + dest[1]
        if not (0 <= origin < total and 0 <= goal < total) or not free[origin] or not free[goal]:
            return None
        gx, gy = dest
        inf = float('inf')
        g_cost = [inf] * total
        g_cost[origin] = 0.0
        previous = [-1] * total
        closed = bytearray(total)
        hypot = math.hypot
        sqrt2 = 1.4142135623730951
        heap = [(hypot(start[0] - gx, start[1] - gy), 0.0, origin)]
        pops = 0
        while heap:
            _, cost, cell = heapq.heappop(heap)
            if closed[cell]:
                continue
            closed[cell] = 1
            pops += 1
            if cancel_event is not None and (pops & 255) == 0 and cancel_event.is_set():
                raise PlanCancelled()
            if cell == goal:
                path = []
                cur = goal
                while cur != -1:
                    cx = cur // ny
                    path.append(self.point((cx, cur - cx * ny)))
                    cur = previous[cur]
                path.reverse()
                return path
            x = cell // ny
            y = cell - x * ny
            up = x + 1 < nx
            dn = x > 0
            rt = y + 1 < ny
            lt = y > 0
            if up:
                nb = cell + ny
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x + 1 - gx, y - gy), alt, nb))
            if dn:
                nb = cell - ny
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x - 1 - gx, y - gy), alt, nb))
            if rt:
                nb = cell + 1
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x - gx, y + 1 - gy), alt, nb))
            if lt:
                nb = cell - 1
                if not closed[nb] and free[nb]:
                    alt = cost + 1.0 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x - gx, y - 1 - gy), alt, nb))
            if up and rt and free[cell + ny] and free[cell + 1]:
                nb = cell + ny + 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x + 1 - gx, y + 1 - gy), alt, nb))
            if up and lt and free[cell + ny] and free[cell - 1]:
                nb = cell + ny - 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x + 1 - gx, y - 1 - gy), alt, nb))
            if dn and rt and free[cell - ny] and free[cell + 1]:
                nb = cell - ny + 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x - 1 - gx, y + 1 - gy), alt, nb))
            if dn and lt and free[cell - ny] and free[cell - 1]:
                nb = cell - ny - 1
                if not closed[nb] and free[nb]:
                    alt = cost + sqrt2 + penalty[nb]
                    if alt < g_cost[nb]:
                        g_cost[nb] = alt
                        previous[nb] = cell
                        heapq.heappush(heap, (alt + hypot(x - 1 - gx, y - 1 - gy), alt, nb))
        return None

    def record_target_approach_entry(self, entry):
        """Record a committed/started TARGET_APPROACH goal to suppress boundary oscillation."""
        if not isinstance(entry, dict):
            return
        tgt = entry.get('target')
        cell = entry.get('cell')
        if tgt is None or cell is None or len(tgt) < 2 or len(cell) < 2:
            return
        tx, ty = float(tgt[0]), float(tgt[1])
        cx, cy = int(cell[0]), int(cell[1])
        best_dist = float(entry.get('best_dist', 0.0))
        min_from_dist = float(entry.get('min_from_dist', 0.0))
        ver = int(entry.get('version', self.version))
        for prev in self._target_approach_history:
            if (math.hypot(prev['target'][0] - tx, prev['target'][1] - ty) <= 0.25
                    and max(abs(prev['cell'][0] - cx), abs(prev['cell'][1] - cy)) <= 2):
                prev['best_dist'] = min(float(prev['best_dist']), best_dist)
                prev['min_from_dist'] = min(float(prev['min_from_dist']), min_from_dist)
                prev['version'] = max(int(prev['version']), ver)
                return
        self._target_approach_history.append({
            'target': [tx, ty],
            'cell': [cx, cy],
            'best_dist': best_dist,
            'min_from_dist': min_from_dist,
            'version': ver,
        })
        if len(self._target_approach_history) > 16:
            self._target_approach_history = self._target_approach_history[-16:]

    @staticmethod
    def _downsample_path(path, step_m=0.30):
        """Uniform arc-length downsampling of ESDF-weighted A* path (NO greedy string-pulling)."""
        if len(path) <= 2:
            return list(path)
        step = max(0.10, float(step_m))
        out = [path[0]]
        acc = 0.0
        for k in range(1, len(path) - 1):
            acc += float(np.linalg.norm(path[k] - path[k - 1]))
            if acc >= step:
                out.append(path[k])
                acc = 0.0
        if float(np.linalg.norm(path[-1] - out[-1])) < 0.05 and len(out) > 1:
            out[-1] = path[-1]
        else:
            out.append(path[-1])
        return out

    def plan(self, p, target=None, reachable=None, cancel_event=None):
        if cancel_event is not None and cancel_event.is_set():
            raise PlanCancelled()
        self._last_target_approach = None
        self.view_targets = []
        parent, safe = self.routes(p, cancel_event=cancel_event) if reachable is None else reachable
        if not parent:
            return None, 'NO_SAFE_CONNECTED_SPACE'
        target_approach_mode = False
        approach_entry = None
        if target is not None:
            dest = self.cell(target)
            if dest not in parent:
                # Target was detected (e.g. front camera) while still inside unknown/envelope space:
                # approach the closest reachable safe cell toward target to unveil & lock it.
                t_xy = np.asarray(target, dtype=float)[:2]
                p_xy = np.asarray(p, dtype=float)[:2]
                cur_dist = float(np.linalg.norm(t_xy - p_xy))
                cells = np.argwhere(parent.mask) if hasattr(parent, 'mask') else np.array(list(parent), dtype=int)
                pts_x = self.lo[0] + (cells[:, 0] + 0.5) * self.res
                pts_y = self.lo[1] + (cells[:, 1] + 0.5) * self.res
                d_to_t = np.hypot(pts_x - t_xy[0], pts_y - t_xy[1])
                esdf_obs = self.esdf_obs()[0]
                clr_m = esdf_obs[cells[:, 0], cells[:, 1]]
                good = clr_m >= 0.15
                cand_idx = np.nonzero(good)[0] if np.any(good) else np.arange(len(cells))
                best_i = int(cand_idx[int(np.argmin(d_to_t[cand_idx]))])
                best_dist = float(d_to_t[best_i])
                cand_dest = (int(cells[best_i, 0]), int(cells[best_i, 1]))
                p_dest = self.point(cand_dest)
                move_dist = float(np.linalg.norm(p_dest - p_xy))
                min_progress = 0.10 if cur_dist <= 1.2 else 0.15
                if not (best_dist < cur_dist - min_progress and move_dist >= 0.12):
                    return None, 'TARGET_ROUTE_UNKNOWN'
                already_visited = bool(self.visits[cand_dest] > 0)
                for prev in self._target_approach_history:
                    if (math.hypot(prev['target'][0] - float(t_xy[0]), prev['target'][1] - float(t_xy[1])) <= 0.25
                            and max(abs(prev['cell'][0] - cand_dest[0]), abs(prev['cell'][1] - cand_dest[1])) <= 2):
                        closer_boundary = best_dist < float(prev['best_dist']) - 0.15
                        closer_aircraft = (not already_visited) and (cur_dist < float(prev['min_from_dist']) - 0.25)
                        if not (closer_boundary or closer_aircraft):
                            return None, 'TARGET_ROUTE_UNKNOWN'
                dest = cand_dest
                target_approach_mode = True
                approach_entry = {
                    'target': [float(t_xy[0]), float(t_xy[1])],
                    'cell': [int(dest[0]), int(dest[1])],
                    'best_dist': float(best_dist),
                    'min_from_dist': float(cur_dist),
                    'version': int(self.version),
                }
                self.policy.selected = p_dest.tolist()
                self.policy.selected_yaw = float(math.atan2(t_xy[1] - p_dest[1], t_xy[0] - p_dest[0]))
        else:
            dest = self.policy.choose(self, p, parent, cancel_event=cancel_event)
            if dest is None:
                return None, 'SEARCH_EXHAUSTED'
        path = None
        if self.s.get('route_search', 'bfs') != 'dijkstra':
            start_cell = self.cell(p)
            if self.inside(start_cell) and safe[start_cell]:
                path = self.clearance_astar(start_cell, dest, safe, cancel_event=cancel_event)
        if not path:
            path = []
            cursor = dest
            while cursor is not None:
                path.append(self.point(cursor))
                cursor = parent[cursor]
            path = path[::-1]
        path[0] = np.asarray(p, dtype=float)[:2]
        if target is not None and self.line(path[-1], target, safe):
            path.append(np.asarray(target, dtype=float)[:2])

        # Uniform arc-length downsampling preserves ESDF-centered corridor clearance
        # (no greedy string-pulling onto 0 cm obstacle corners).
        wp_step = float(self.s.get('path_downsample_m', 0.30))
        route = self._downsample_path(path, step_m=wp_step)

        # Consume FUEL ATSP ordered tour [vp_1, vp_2, ...] directly when vp_2 fits within horizon
        # (replaces ad-hoc _try_chain_second_viewpoint).
        tour = getattr(self.policy, 'selected_tour', None)
        if target is None and tour and len(tour) >= 2:
            horizon = float(self.s.get('continuous_horizon_m', 2.5))
            leg1_dist = sum(
                float(np.linalg.norm(route[k] - route[k - 1]))
                for k in range(1, len(route))
            )
            rem_m = horizon - leg1_dist
            if leg1_dist < horizon * 0.78 and rem_m >= 0.55:
                vp2 = tour[1]
                c2 = tuple(vp2['cell'])
                if c2 != dest and c2 in parent and safe[c2]:
                    leg2_path = self.clearance_astar(dest, c2, safe, cancel_event=cancel_event)
                    if leg2_path and len(leg2_path) >= 2:
                        leg2_route = self._downsample_path(leg2_path, step_m=wp_step)
                        # Guard against appending hairpin U-turns into a single B-spline trajectory.
                        p_in_ref = route[0]
                        for k_b in range(len(route) - 2, -1, -1):
                            p_in_ref = route[k_b]
                            if float(np.linalg.norm(route[-1] - p_in_ref)) >= 0.35:
                                break
                        p_out_ref = leg2_route[-1]
                        for k_f in range(1, len(leg2_route)):
                            p_out_ref = leg2_route[k_f]
                            if float(np.linalg.norm(p_out_ref - leg2_route[0])) >= 0.35:
                                break
                        d_in = route[-1] - p_in_ref
                        d_out = p_out_ref - leg2_route[0]
                        n_in = float(np.linalg.norm(d_in))
                        n_out = float(np.linalg.norm(d_out))
                        max_turn_rad = math.radians(float(self.s.get('tour_vp2_max_turn_deg', 85.0)))
                        turn_rad = 0.0
                        if n_in > 1e-4 and n_out > 1e-4:
                            in_yaw = math.atan2(float(d_in[1]), float(d_in[0]))
                            out_yaw = math.atan2(float(d_out[1]), float(d_out[0]))
                            turn_rad = abs(math.atan2(math.sin(out_yaw - in_yaw), math.cos(out_yaw - in_yaw)))
                        if turn_rad <= max_turn_rad:
                            acc = leg1_dist
                            appended = False
                            for k in range(1, len(leg2_route)):
                                seg = float(np.linalg.norm(leg2_route[k] - route[-1]))
                                if seg < 0.05:
                                    continue
                                if acc + seg > horizon:
                                    clipped = route[-1] + (leg2_route[k] - route[-1]) * ((horizon - acc) / seg)
                                    if float(np.linalg.norm(clipped - route[-1])) >= 0.15 and self.line(route[-1], clipped, safe):
                                        acc += float(np.linalg.norm(clipped - route[-1]))
                                        route.append(clipped)
                                        appended = True
                                    break
                                route.append(leg2_route[k])
                                acc += seg
                                appended = True
                            if appended and isinstance(self.policy.status, dict):
                                self.policy.status['tour_continued_vp2'] = {
                                    'point': [round(float(vp2['point'][0]), 3), round(float(vp2['point'][1]), 3)],
                                    'gain': round(float(vp2.get('gain', 0.0)), 2),
                                    'dist_m': round(float(acc - leg1_dist), 2),
                                    'turn_deg': round(math.degrees(turn_rad), 1),
                                }

        if len(route) <= 1 and target is not None:
            return None, 'TARGET_ROUTE_UNKNOWN'
        if target_approach_mode and approach_entry is not None:
            self.record_target_approach_entry(approach_entry)
            self._last_target_approach = approach_entry
        reason_out = (
            'TARGET_APPROACH' if target_approach_mode
            else ('TARGET' if target is not None else 'FRONTIER_AND_COVERAGE')
        )
        if target is None:
            self.view_targets = route_view_targets(route, getattr(self.policy, 'selected_tour', []), self.res)
        return [v.tolist() for v in route[1:]], reason_out

    def visit(self, p, yaw=None):
        x, y = self.cell(p)
        r = max(1, round(0.4 / self.res))
        self.visits[max(0, x - r):x + r + 1, max(0, y - r):y + r + 1] += 1
        self.policy.update(self)
        self.policy.visit(self, p, yaw=yaw)

    def observation(self, p, yaw, hfov=87.0, history=(), force=False):
        p = np.asarray(p, dtype=float)[:2]
        radius = float(self.s.get('observation_radius_m', 2.0))
        start = self.cell(p)
        r = math.ceil(radius / self.res)
        x, y = np.ogrid[
            max(0, start[0] - r):min(self.n[0], start[0] + r + 1),
            max(0, start[1] - r):min(self.n[1], start[1] + r + 1),
        ]
        dx = self.lo[0] + (x + 0.5) * self.res - p[0]
        dy = self.lo[1] + (y + 0.5) * self.res - p[1]
        disk = (dx * dx + dy * dy) <= radius ** 2
        local = self.g[x, y]
        free = (local == 0) & disk
        known = np.count_nonzero((local != -1) & disk) / max(1, np.count_nonzero(disk))
        covered = 1.0 if self.pure_exploration else (
            np.count_nonzero(self.cover[x, y] & free) / max(1, np.count_nonzero(free))
        )
        base = {'known_fraction': float(known), 'floor_fraction': float(covered), 'gain': 0.0}
        if not force and known >= 0.9 and covered >= 0.85:
            return {**base, 'needed': False, 'reason': 'SURROUNDINGS_OBSERVED'}
        max_turn = math.radians(float(self.s.get('observation_max_turn_deg', 120.0)))
        best = None
        for delta in (-max_turn, -max_turn * 0.5, max_turn * 0.5, max_turn):
            heading = yaw + delta
            if any(
                np.linalg.norm(p - np.asarray(old['position'])[:2]) < 0.65
                and (old.get('full') or abs(math.atan2(math.sin(heading - old['yaw']), math.cos(heading - old['yaw']))) < math.radians(hfov) * 0.65)
                for old in history
            ):
                continue
            rays = np.linspace(heading - math.radians(hfov) / 2.0, heading + math.radians(hfov) / 2.0, 17)
            distances = np.arange(self.res, radius + self.res, self.res * 0.7)
            cx = np.floor((p[0] - self.lo[0] + np.cos(rays)[:, None] * distances) / self.res).astype(int)
            cy = np.floor((p[1] - self.lo[1] + np.sin(rays)[:, None] * distances) / self.res).astype(int)
            inside = (cx >= 0) & (cy >= 0) & (cx < self.n[0]) & (cy < self.n[1])
            gx, gy = cx.clip(0, self.n[0] - 1), cy.clip(0, self.n[1] - 1)
            values = self.g[gx, gy]
            clear = inside & (values == 0)
            open_before = np.ones_like(clear)
            open_before[:, 1:] = np.logical_and.accumulate(clear[:, :-1], axis=1)
            ids = gx * self.n[1] + gy
            unseen = np.unique(ids[open_before & inside & (values == -1)]).size
            ground = 0 if self.pure_exploration else np.unique(
                ids[open_before & clear & ~self.cover[gx, gy] & (distances > 0.6)]
            ).size
            gain = unseen + 0.12 * ground * (self.res / 0.2)
            score = gain / (1.0 + abs(delta) / math.pi)
            if best is None or score > best['score']:
                best = {'delta': float(delta), 'gain': float(gain), 'score': float(score)}
        threshold = float(self.s.get('observation_min_gain', 5.0))
        if force:
            threshold = min(threshold, 1.0)
        if best is None or best['gain'] < threshold:
            return {**base, 'needed': False, 'reason': 'NO_USEFUL_NEW_VIEW'}
        return {**base, **best, 'needed': True, 'reason': 'OBSERVE_UNSEEN_SECTOR'}

    def planning_copy(self):
        return RealFlightSilGrid.from_worker_payload(self.to_worker_payload())

    def to_thread_snapshot(self):
        """Zero-pickle read-only snapshot for in-process GIL-free C++ worker thread."""
        esdf_cache = None
        if self._esdf_obs_ver == self.version and self._esdf_obs_cache is not None:
            esdf_cache = (
                self._esdf_obs_cache[0].copy(),
                self._esdf_obs_cache[1].copy(),
                self._esdf_obs_cache[2].copy(),
            )
        sdf_cache = None
        if self._sdf_ver == self.version and self._sdf_cache is not None:
            sdf_cache = (
                self._sdf_cache[0].copy(),
                self._sdf_cache[1].copy(),
                self._sdf_cache[2].copy(),
            )
        return {
            'settings': dict(self.s),
            'bounds': list(self.bounds),
            'res': self.res,
            'height': self.height,
            'body': self.body,
            'g': self.g.copy(),
            'cover': self.cover.copy(),
            'visits': self.visits.copy(),
            'safe_mask': self.safe().copy(),
            'esdf_obs_cache': esdf_cache,
            'sdf_cache': sdf_cache,
            'version': self.version,
            'cover_version': self.cover_version,
            'pure_exploration': self.pure_exploration,
            'decisions': int(self.policy.decisions),
            'attempts': [
                (p.copy(), frozenset(u), frozenset(f)) for p, u, f in self.policy.attempts
            ],
            'goal_hint': None if self.goal_hint is None else np.asarray(self.goal_hint, dtype=float).copy(),
            'heading_hint': self.heading_hint,
            'target_approach_history': [dict(e) for e in self._target_approach_history],
        }

    @classmethod
    def from_thread_snapshot(cls, snap):
        grid = cls(
            snap['settings'],
            snap['height'],
            snap['body'],
            bounds=snap['bounds'],
            res=snap['res'],
        )
        grid.g = snap['g']
        grid.cover = snap['cover']
        grid.visits = snap['visits']
        grid._obs_safe_mask_in_sil = snap['safe_mask']
        grid.version = int(snap['version'])
        grid.cover_version = int(snap['cover_version'])
        if snap.get('esdf_obs_cache') is not None:
            grid._esdf_obs_cache = snap['esdf_obs_cache']
            grid._esdf_obs_ver = grid.version
        if snap.get('sdf_cache') is not None:
            grid._sdf_cache = snap['sdf_cache']
            grid._sdf_ver = grid.version
        grid.pure_exploration = bool(snap['pure_exploration'])
        grid.policy.decisions = int(snap['decisions'])
        grid.policy.attempts = list(snap['attempts'])
        grid.goal_hint = snap['goal_hint']
        grid.heading_hint = snap['heading_hint']
        grid._target_approach_history = [dict(e) for e in (snap.get('target_approach_history') or [])]
        return grid

    def to_worker_payload(self):
        """Compact pure-numeric snapshot for ProcessPoolExecutor(spawn) (Fix-2 & Fix-8)."""
        return {
            'settings': deepcopy(self.s),
            'bounds': list(self.bounds),
            'res': self.res,
            'height': self.height,
            'body': self.body,
            'g': self.g.copy(),
            'cover': self.cover.copy(),
            'visits': self.visits.copy(),
            'safe_mask': self.safe().copy(),
            'version': self.version,
            'cover_version': self.cover_version,
            'pure_exploration': self.pure_exploration,
            'decisions': int(self.policy.decisions),
            'attempts': [
                (p.tolist(), list(u), list(f)) for p, u, f in self.policy.attempts
            ],
            'goal_hint': None if self.goal_hint is None else np.asarray(self.goal_hint, dtype=float).tolist(),
            'heading_hint': self.heading_hint,
            'target_approach_history': [dict(e) for e in self._target_approach_history],
        }

    @classmethod
    def from_worker_payload(cls, payload):
        grid = cls(
            payload['settings'],
            payload['height'],
            payload['body'],
            bounds=payload['bounds'],
            res=payload['res'],
        )
        grid.g = np.asarray(payload['g'], dtype=np.int8).copy()
        grid.cover = np.asarray(payload['cover'], dtype=bool).copy()
        grid.visits = np.asarray(payload['visits'], dtype=np.int16).copy()
        grid._obs_safe_mask_in_sil = np.asarray(payload['safe_mask'], dtype=bool).copy()
        grid.version = int(payload['version'])
        grid.cover_version = int(payload['cover_version'])
        grid.pure_exploration = bool(payload['pure_exploration'])
        grid.policy.decisions = int(payload['decisions'])
        grid.policy.attempts = [
            (np.asarray(p, dtype=float), set(u), set(f)) for p, u, f in payload['attempts']
        ]
        grid.goal_hint = None if payload['goal_hint'] is None else np.asarray(payload['goal_hint'], dtype=float)
        grid.heading_hint = payload['heading_hint']
        grid._target_approach_history = [dict(e) for e in (payload.get('target_approach_history') or [])]
        return grid
