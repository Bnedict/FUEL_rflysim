"""Stage-1 C++ vs Python parity, atomic cancellation, and multi-scale speedup tests."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import unittest
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_EXP2 = _ROOT.parent
for _p in (_ROOT / '程序文件', _EXP2 / '3.实飞测试/程序文件'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sil_cpp_runtime
from sil_exploration_policy import FrontierPolicy, PlanCancelled
from sil_grid_adapter import RealFlightSilGrid
from sil_handover_planner import SilHandoverPlanner, worker_plan_route
from sil_smooth_trajectory import SmoothTrajectory, hull_free, norm_bound


@contextmanager
def _cpp_disabled():
    prev = os.environ.get('SIL_CPP_DISABLE')
    os.environ['SIL_CPP_DISABLE'] = '1'
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop('SIL_CPP_DISABLE', None)
        else:
            os.environ['SIL_CPP_DISABLE'] = prev


def _make_grid(size_m=4.0, res=0.05, seed=7):
    rng = np.random.default_rng(seed)
    half = 0.5 * size_m
    bounds = [-half, -half, half, half]
    cfg = json.loads((_ROOT / '配置.json').read_text(encoding='utf-8'))
    sil_cfg = dict(cfg['search']['sil_planner'])
    sil_cfg.update(
        resolution=res,
        bounds_m=bounds,
        pure_exploration_mode=True,
        planning_mode='preplan',
        continuous_handover=True,
        trajectory_type='bspline',
    )
    g = RealFlightSilGrid(sil_cfg, height=0.4, body_radius=0.20, bounds=bounds, res=res)
    nx, ny = g.g.shape
    g.g[:, :] = 0
    # Add unknown frontier band on right & top
    g.g[int(nx * 0.78):, :] = -1
    g.g[:, int(ny * 0.82):] = -1
    # Add several obstacle pillars
    for _ in range(max(3, int(size_m))):
        px = int(rng.integers(int(nx * 0.2), int(nx * 0.7)))
        py = int(rng.integers(int(ny * 0.2), int(ny * 0.7)))
        r = max(2, int(0.20 / res))
        g.g[max(2, px - r):min(nx - 2, px + r), max(2, py - r):min(ny - 2, py + r)] = 1
    # Keep start area clear
    sx, sy = g.cell([0.0, 0.0])
    g.g[max(0, sx - 6):min(nx, sx + 6), max(0, sy - 6):min(ny, sy + 6)] = 0
    g.version += 1
    g._safe_cache = None
    g._esdf_obs_cache = None
    g._sdf_cache = None
    return g, sil_cfg


class TestSilCppParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = sil_cpp_runtime.get_backend(allow_compile=True)
        if cls.backend is None:
            raise unittest.SkipTest(f'C++ backend unavailable: {sil_cpp_runtime.backend_error()}')

    def test_p0_graph_search_parity(self):
        g, _ = _make_grid(size_m=4.0, res=0.05, seed=11)
        safe = g.safe()
        start = g.cell([0.0, 0.0])
        free_cells = np.argwhere(safe)
        rng = np.random.default_rng(42)
        picks = rng.choice(len(free_cells), size=min(20, len(free_cells)), replace=False)
        goals = [(int(free_cells[i, 0]), int(free_cells[i, 1])) for i in picks]

        d_cpp, prev_cpp, _, _ = FrontierPolicy._shortest_safe_paths(g, start, goals, safe, return_prev=True)
        with _cpp_disabled():
            d_py, prev_py, _, _ = FrontierPolicy._shortest_safe_paths(g, start, goals, safe, return_prev=True)

        self.assertEqual(set(d_cpp.keys()), set(d_py.keys()))
        for gc in d_py:
            self.assertAlmostEqual(d_cpp[gc], d_py[gc], places=6)

        # Single-target A* parity
        for gc in goals[:8]:
            a_cpp = FrontierPolicy._shortest_safe_astar(g, start, gc, safe)
            with _cpp_disabled():
                a_py = FrontierPolicy._shortest_safe_astar(g, start, gc, safe)
            if a_py is None:
                self.assertIsNone(a_cpp)
            else:
                self.assertIsNotNone(a_cpp)
                self.assertAlmostEqual(a_cpp, a_py, places=6)

        # Clearance A* parity (compare total path cost under identical ESDF penalty)
        esdf = g.esdf_obs()[0]
        margin = float(g.s.get('astar_esdf_margin_m', 0.25))
        inv_res = 1.0 / float(g.res)

        def path_cost(pts):
            total = 0.0
            for k in range(1, len(pts)):
                c0 = g.cell(pts[k - 1])
                c1 = g.cell(pts[k])
                step = math.hypot(c1[0] - c0[0], c1[1] - c0[1])
                pen = 0.22 * max(0.0, (margin - float(esdf[c1])) * inv_res)
                total += step + pen
            return total

        for gc in goals[:5]:
            p_cpp = g.clearance_astar(start, gc, safe)
            with _cpp_disabled():
                p_py = g.clearance_astar(start, gc, safe)
            if p_py is None:
                self.assertIsNone(p_cpp)
            else:
                self.assertIsNotNone(p_cpp)
                self.assertAlmostEqual(path_cost(p_cpp), path_cost(p_py), places=5)

    def test_p1_los_and_viewpoint_and_choose_parity(self):
        g, _ = _make_grid(size_m=4.0, res=0.05, seed=19)
        safe = g.safe()
        parent, _ = g.routes([0.0, 0.0])

        # Record a visit so attempt-dedup CSR path is exercised too
        g.visit([0.0, 0.0], yaw=0.0)
        g.visit([0.2, 0.1], yaw=0.4)

        # Batch LOS exact boolean parity
        rng = np.random.default_rng(123)
        vp_pts = rng.uniform(-1.5, 1.5, size=(24, 2))
        tg_pts = rng.uniform(-1.5, 1.5, size=(16, 2))
        v_cpp = FrontierPolicy._batch_los_visible_multi(g, vp_pts, tg_pts, 3.0)
        with _cpp_disabled():
            v_py = FrontierPolicy._batch_los_visible_multi(g, vp_pts, tg_pts, 3.0)
        np.testing.assert_array_equal(v_cpp, v_py)

        # Full choose() parity on 4m x 4m (6400 cells < 8000, so both use exact full-res ATSP)
        g_cpp = g.planning_copy()
        g_py = g.planning_copy()
        p_cpp, _ = g_cpp.routes([0.0, 0.0])
        p_py, _ = g_py.routes([0.0, 0.0])

        c_cpp = g_cpp.policy.choose(g_cpp, [0.0, 0.0], p_cpp)
        with _cpp_disabled():
            c_py = g_py.policy.choose(g_py, [0.0, 0.0], p_py)

        self.assertEqual(c_cpp, c_py)
        self.assertAlmostEqual(g_cpp.policy.selected_yaw, g_py.policy.selected_yaw, places=6)
        self.assertAlmostEqual(g_cpp.policy.status['tour_cost_m'], g_py.policy.status['tour_cost_m'], places=3)

    def test_p2_hull_free_norm_bound_and_bspline_parity(self):
        g, _ = _make_grid(size_m=4.0, res=0.05, seed=29)
        safe = g.safe()
        rng = np.random.default_rng(99)

        # 200 random polygons SAT hull_free exact boolean parity
        for _ in range(200):
            cx, cy = rng.uniform(-1.6, 1.6, size=2)
            pts = np.column_stack([
                cx + rng.uniform(-0.35, 0.35, size=4),
                cy + rng.uniform(-0.35, 0.35, size=4),
                np.full(4, 0.4),
            ])
            h_cpp = hull_free(pts, g, safe)
            with _cpp_disabled():
                h_py = hull_free(pts, g, safe)
            self.assertEqual(h_cpp, h_py)

        # norm_bound parity across degrees 2..5
        for n in (2, 3, 4, 5):
            ctrl = rng.uniform(-1.5, 1.5, size=(n, 3))
            b_cpp = norm_bound(ctrl)
            with _cpp_disabled():
                b_py = norm_bound(ctrl)
            self.assertAlmostEqual(b_cpp, b_py, places=7)

        # Full B-spline handover trajectory parity
        route, reason = g.plan([0.0, 0.0])
        self.assertIsNotNone(route, f'plan failed: {reason}')
        pts = np.array([[0.0, 0.0, 0.4]] + [[p[0], p[1], 0.4] for p in route], dtype=float)
        v0 = np.array([0.25, 0.05, 0.0], dtype=float)
        a0 = np.array([0.05, -0.02, 0.0], dtype=float)

        t_cpp = SmoothTrajectory(pts, g, 0.50, 0.55, 1.4, start_vel=v0, start_acc=a0, trajectory_type='bspline')
        with _cpp_disabled():
            t_py = SmoothTrajectory(pts, g, 0.50, 0.55, 1.4, start_vel=v0, start_acc=a0, trajectory_type='bspline')

        self.assertEqual(t_cpp.consumed, t_py.consumed)
        self.assertAlmostEqual(t_cpp.duration, t_py.duration, places=5)
        np.testing.assert_allclose(t_cpp.bspline_control, t_py.bspline_control, atol=1e-5)

    def test_atomic_epoch_cancellation_in_cpp(self):
        # Large 20m x 20m grid: cancel immediately via atomic epoch before search finishes
        g, _ = _make_grid(size_m=20.0, res=0.05, seed=3)
        safe = g.safe()
        eng = self.backend.create_engine()
        try:
            eng.set_active_epoch(10)
            # Pre-cancel by setting active_epoch != job_epoch
            eng.set_active_epoch(11)
            sil_cpp_runtime.set_thread_cancel_context(eng, 10)
            t0 = time.perf_counter()
            with self.assertRaises(PlanCancelled):
                FrontierPolicy._shortest_safe_paths(g, (10, 10), [(300, 300)], safe)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 5.0)
        finally:
            sil_cpp_runtime.set_thread_cancel_context(None, 0)
            eng.close()

    def test_dual_backend_cpp_thread_and_python_fallback(self):
        g, sil_cfg = _make_grid(size_m=4.0, res=0.05, seed=5)
        # 1. C++ thread backend
        planner_cpp = SilHandoverPlanner(sil_cfg, use_process_pool=True, backend='auto')
        try:
            self.assertTrue(planner_cpp.warmup(timeout_s=10.0))
            self.assertEqual(planner_cpp.exec_backend, 'cpp_thread')
            self.assertIsNotNone(planner_cpp._cpp_engine)
            self.assertTrue(planner_cpp.submit_route_plan(g, [0.0, 0.0], None, heading_hint=0.0))
            deadline = time.monotonic() + 5.0
            polled = None
            while time.monotonic() < deadline and polled is None:
                polled = planner_cpp.poll_route_plan()
                if polled is None:
                    time.sleep(0.005)
            self.assertIsNotNone(polled)
            res, _ = polled
            self.assertGreaterEqual(len(res['route']), 1)
        finally:
            planner_cpp.shutdown()
            self.assertIsNone(planner_cpp._cpp_engine)

        # 2. Explicit Python spawn fallback backend
        planner_py = SilHandoverPlanner(sil_cfg, use_process_pool=True, backend='python_process')
        try:
            self.assertTrue(planner_py.warmup(timeout_s=15.0))
            self.assertEqual(planner_py.exec_backend, 'python_process')
            self.assertIsNone(planner_py._cpp_engine)
        finally:
            planner_py.shutdown()

    def test_tangent_yaw_contract_prefers_observable_viewpoint_and_avoids_blind_revisit(self):
        from sil_realflight_node import trajectory_yaw_reference

        # Build a corridor with:
        # 1) A side-blind frontier on the north wall of an east-west corridor (y = -0.5)
        # 2) A head-on frontier directly ahead to the north-west that IS tangent-observable
        g, _ = _make_grid(size_m=6.0, res=0.05, seed=7)
        g.s['yaw_planner'] = {'enabled': False, 'max_rate_rad_s': 1.0, 'max_acc_rad_s2': 1.5}
        g.g[:, :] = 0
        # Narrow east-west corridor along y in [-1.2, -0.2] (x in [-0.5, 2.6]) with a wall separating y >= -0.2
        nx, ny = g.g.shape
        x_coords = g.lo[0] + (np.arange(nx) + 0.5) * g.res
        y_coords = g.lo[1] + (np.arange(ny) + 0.5) * g.res
        X, Y = np.meshgrid(x_coords, y_coords, indexing='ij')
        # Wall between y = -0.15 and y = 0.25 for x in [0.6, 2.0]
        g.g[(X >= 0.6) & (X <= 2.0) & (Y >= -0.15) & (Y <= 0.25)] = 1
        # Frontier A (east side-blind): unknown alcove north of east end (x in [2.1, 2.8], y in [0.4, 1.5])
        g.g[(X >= 2.1) & (X <= 2.8) & (Y >= 0.4) & (Y <= 1.5)] = -1
        # Frontier B (head-on observable): unknown region directly west/north-west (x in [-2.8, -1.8], y in [-0.6, 0.6])
        g.g[(X >= -2.8) & (X <= -1.8) & (Y >= -0.6) & (Y <= 0.6)] = -1
        g.version += 1
        g._safe_cache = None
        g._esdf_obs_cache = None

        # Mark the east corridor as already visited once (simulating first pass)
        g.visits[(X >= 1.5) & (X <= 2.6) & (Y >= -1.0) & (Y <= 0.1)] = 2

        parent, _ = g.routes([0.0, -0.5])
        chosen = g.policy.choose(g, [0.0, -0.5], parent)
        self.assertIsNotNone(chosen)
        # Must select a tangent-observable viewpoint instead of bouncing back to a blind revisited side wall
        self.assertTrue(g.policy.selected_tour[0].get('tangent_observable', False))

        # Verify trajectory_yaw_reference stays tangent-locked while moving, glances at target_yaw when stopped
        class _DummyTraj:
            yaw_trajectory = None
            target_yaw = 1.57
            def sample(self, t):
                if t < 1.0:
                    return np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0, 0.0]), np.zeros(3)
                return np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0]), np.zeros(3)

        cmd_move, _, _, _ = trajectory_yaw_reference(_DummyTraj(), 0.5, 0.0, 0.0, 0.02, 0.01, rate_limit=1.0)
        self.assertAlmostEqual(cmd_move, 0.0, places=3)
        cmd_stop, _, _, _ = trajectory_yaw_reference(_DummyTraj(), 1.5, 0.0, 0.0, 0.02, 0.01, rate_limit=1.0)
        self.assertGreater(cmd_stop, 0.005)

        # Verify to_thread_snapshot reuses cached esdf_obs
        _ = g.esdf_obs()
        snap = g.to_thread_snapshot()
        self.assertIsNotNone(snap.get('esdf_obs_cache'))
        g2 = RealFlightSilGrid.from_thread_snapshot(snap)
        self.assertEqual(g2._esdf_obs_ver, g2.version)
        self.assertIsNotNone(g2._esdf_obs_cache)

    def test_stage2a_vectorized_sample_positions_and_physical_timing(self):
        from sil_realflight_node import compute_near_safety_window_s

        g, sil_cfg = _make_grid(size_m=4.0, res=0.05, seed=29)
        route, _ = g.plan([0.0, 0.0])
        pts = np.array([[0.0, 0.0, 0.4]] + [[p[0], p[1], 0.4] for p in route], dtype=float)
        for traj_type in ('bspline', 'bezier'):
            traj = SmoothTrajectory(pts, g, 0.50, 0.55, 1.4, trajectory_type=traj_type)
            ts = np.linspace(0.0, traj.duration, 41)
            vec = traj.sample_positions(ts)
            ref = np.array([traj.sample(float(t))[0] for t in ts])
            np.testing.assert_allclose(vec, ref, atol=1e-12)

        # Physical near-window shrinks when plan_p95_ms is fast (30 ms) vs slow (250 ms)
        w_fast = compute_near_safety_window_s([0.30, 0.0], 0.55, reaction_s=0.10, map_age_s=0.15, plan_p95_ms=30.0)
        w_slow = compute_near_safety_window_s([0.30, 0.0], 0.55, reaction_s=0.10, map_age_s=0.15, plan_p95_ms=250.0)
        self.assertLess(w_fast, 1.15)
        self.assertGreater(w_slow, w_fast + 0.15)

        # Physical explore lead_s in cpp_thread mode drops below slow-Python 0.50s floor
        sil_cfg['handover_explore_lead_min_s'] = 0.50
        planner = SilHandoverPlanner(sil_cfg, use_process_pool=True, backend='auto')
        try:
            self.assertTrue(planner.warmup(timeout_s=10.0))
            self.assertEqual(planner.exec_backend, 'cpp_thread')
            for _ in range(5):
                planner.plan_ms_history.append(35.0)
            lead_cpp = planner._compute_explore_lead_s()
            self.assertLess(lead_cpp, 0.25)
            self.assertGreaterEqual(lead_cpp, 0.18)
        finally:
            planner.shutdown()

    def test_stage2b_incremental_fis_exactness_and_reuse(self):
        # 12m x 12m map with multiple distant frontier clusters; update only one small corner
        g, _ = _make_grid(size_m=12.0, res=0.05, seed=13)
        g.g[:, :] = 0
        nx, ny = g.g.shape
        # Four separate unknown pockets near the 4 corners
        g.g[:35, :35] = -1
        g.g[nx - 35:, :35] = -1
        g.g[:35, ny - 35:] = -1
        g.g[nx - 35:, ny - 35:] = -1
        g.version += 1
        g._safe_cache = None
        g._esdf_obs_cache = None

        parent1, _ = g.routes([0.0, 0.0])
        c1 = g.policy.choose(g, [0.0, 0.0], parent1)
        self.assertIsNotNone(c1)
        self.assertEqual(g.policy.status['fis_stats']['mode'], 'full_cold')

        # Reveal a small local patch inside only the bottom-left pocket
        g.g[20:35, 20:35] = 0
        g.version += 1
        g._safe_cache = None
        g._esdf_obs_cache = None

        parent2, _ = g.routes([0.3, 0.2])
        c2_inc = g.policy.choose(g, [0.3, 0.2], parent2)
        fis_st = g.policy.status['fis_stats']
        self.assertIn(fis_st['mode'], ('incremental_roi', 'full_with_vp_reuse'))
        self.assertGreater(fis_st['reused_clusters'], 0)
        self.assertGreater(fis_st['reused_vps'], 0)

        # Compare against a completely cold FrontierPolicy on the exact same updated grid
        g_cold = g.planning_copy()
        parent_cold, _ = g_cold.routes([0.3, 0.2])
        c2_cold = g_cold.policy.choose(g_cold, [0.3, 0.2], parent_cold)
        self.assertEqual(c2_inc, c2_cold)
        self.assertAlmostEqual(g.policy.selected_yaw, g_cold.policy.selected_yaw, places=6)


if __name__ == '__main__':
    unittest.main()
