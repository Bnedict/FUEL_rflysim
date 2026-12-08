"""Unit tests for sil_handover_planner, sil_realflight_node safety contracts, and field_ops bundle.

Covers v1.2 contracts: Fix-2, Fix-3, Fix-6, Fix-7, Fix-8, Fix-9, Fix-10.
"""
import cv2
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import unittest
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_EXP2 = _ROOT.parent
_EXP1_RF = _EXP2.parent / '实验一视觉下单机自主避障导航/3.实飞测试'
for _p in (_EXP2 / '3.实飞测试/程序文件', _ROOT / '程序文件'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from field_grid import ObservedGrid
from sil_grid_adapter import RealFlightSilGrid
from sil_handover_planner import SilHandoverPlanner, resolve_speed_tier
from sil_realflight_node import (
    PublishJitterTracker,
    bspline_cruise_corridor_safe,
    bspline_cruise_corridor_status,
    compute_near_safety_window_s,
    eval_search_blockers,
    physical_braking_line_allowed,
    resolve_active_target_hint,
    should_take_output_ownership,
    spline_horizon_safe,
)


def _make_room(w=80, h=80, origin=(-2.0, -2.0), obstacle_rect=None, unknown_col=68):
    rows = []
    for ry in range(h):
        line = []
        for cx in range(w):
            if cx >= unknown_col:
                line.append('?')
            elif obstacle_rect is not None and (
                obstacle_rect[0] <= cx <= obstacle_rect[1] and obstacle_rect[2] <= ry <= obstacle_rect[3]
            ):
                line.append('#')
            else:
                line.append('.')
        rows.append(''.join(line))
    view = {
        'resolution': 0.05,
        'height': 0.4,
        'inflation': 0.15,
        'search_grid': {
            'collision_model': 'inflated_center_v2',
            'memory_model': 'persistent_session_v1',
            'observation_model': 'centre_free_probability_v1',
            'revision': 'rev-test',
            'stamp': 10.0,
            'origin': list(origin),
            'rows': rows,
        },
    }
    obs = ObservedGrid(view, 'rev-test', 0.4, 0.15, 10.05)
    cfg = json.loads((_ROOT / '配置.json').read_text(encoding='utf-8'))
    sil_cfg = dict(cfg['search']['sil_planner'])
    grid_settings = {
        **sil_cfg,
        'resolution': 0.05,
        'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        'pure_exploration_mode': True,
    }
    sil_grid = RealFlightSilGrid(grid_settings, height=0.4, body_radius=0.20)
    sil_grid.sync_from_observed_grid(obs)
    return cfg, obs, sil_grid


class TestSilHandoverRealFlight(unittest.TestCase):
    def test_fix7_output_ownership_never_hijacks_takeoff_braking_landing(self):
        self.assertTrue(should_take_output_ownership('HOVER', True))
        self.assertFalse(should_take_output_ownership('HOVER', False))
        for protected_phase in ('READY', 'TAKEOFF', 'BRAKING', 'LANDING', 'LANDED', 'TAKEN_OVER', 'NAVIGATING'):
            self.assertFalse(
                should_take_output_ownership(protected_phase, True),
                f'output() must NEVER take ownership in phase {protected_phase}',
            )

    def test_fix6_fix8_search_blockers_and_pure_exploration(self):
        cfg = json.loads((_ROOT / '配置.json').read_text(encoding='utf-8'))
        # Unwarmed worker blocks even in pure exploration mode (Fix-8).
        b_cold = eval_search_blockers(cfg, {}, axes_ready=False, pure_exploration=True, worker_warm=False)
        self.assertTrue(any('预热' in msg for msg in b_cold))

        # Warmed worker + pure_exploration=True bypasses ET10 model/axes checks cleanly (Fix-6).
        b_pure = eval_search_blockers(cfg, {}, axes_ready=False, pure_exploration=True, worker_warm=True)
        self.assertEqual(b_pure, [])

        # Full search mode requires camera/model/axes readiness.
        b_full = eval_search_blockers(cfg, {}, axes_ready=False, pure_exploration=False, worker_warm=True)
        self.assertGreaterEqual(len(b_full), 3)

    def test_fix2_fix8_spawn_pool_warmup_plan_and_live_grid_rehydration(self):
        cfg, obs, sil_grid = _make_room()
        sil_cfg = dict(cfg['search']['sil_planner'])
        sil_cfg.update(planning_mode='preplan', continuous_handover=True, trajectory_type='bspline', no_directed_scan=True)
        planner = SilHandoverPlanner(sil_cfg, use_process_pool=True)
        try:
            self.assertTrue(planner.warmup(timeout_s=20.0))
            self.assertIsNotNone(planner.worker_pid)
            self.assertNotEqual(planner.worker_pid, 0)

            # Submit route plan across real spawn process boundary.
            ok = planner.submit_route_plan(sil_grid, [-1.0, 0.0], None, heading_hint=0.0)
            self.assertTrue(ok)
            deadline = time.monotonic() + 10.0
            polled = None
            while time.monotonic() < deadline and polled is None:
                polled = planner.poll_route_plan()
                if polled is None:
                    time.sleep(0.02)
            self.assertIsNotNone(polled)
            res, _ = polled
            self.assertGreaterEqual(len(res['route']), 1)

            # Build low-speed .207 tier1 (0.20 m/s) starting trajectory and execute C2 handover via spawn worker.
            tier = resolve_speed_tier(0.20, sil_cfg)
            self.assertAlmostEqual(tier['handover_min_speed_mps'], 0.07, places=3)
            traj1, tail = planner.build_start_trajectory(
                sil_grid, [-1.0, 0.0], [[0.0, 0.0]],
                height=0.4, max_vel=0.20, max_acc=0.25, start_yaw=0.0,
            )
            self.assertIsNotNone(traj1)
            planner.start_trajectory(traj1, now=100.0, route_tail=[[0.8, 0.0]])

            # Advance into the actual handover window (near end of traj1 while cruising >= 0.07 m/s).
            elapsed_sub = max(0.45, traj1.duration - 2.2)
            t_sub = 100.0 + elapsed_sub
            p_sub, _, _ = traj1.sample(elapsed_sub)
            submitted = planner.maybe_submit_handover(
                t_sub, sil_grid, p_sub, 0.0, height=0.4, max_vel=0.20, max_acc=0.25,
            )
            self.assertTrue(submitted, f'Handover not submitted: {planner.handover_stats}')
            self.assertIsNotNone(planner.pending_handover)

            # Wait for spawn worker completion
            fut = planner.pending_handover['future']
            res_ho = fut.result(timeout=10.0)
            self.assertEqual(res_ho['status'], 'OK')

            # Commit at exact t_h_abs + 0.01 s
            t_commit = planner.pending_handover['t_h_abs'] + 0.01
            p_at_c, _, _ = traj1.sample(t_commit - 100.0)
            info = planner.try_commit_handover(
                t_commit, sil_grid, p_at_c, 0.0, max_vel=0.20, inputs_healthy=True,
            )
            self.assertIsNotNone(info, f'Handover failed: {planner.handover_stats}')
            self.assertLess(info['dp'], 1e-5)
            self.assertLess(info['dv'], 1e-5)
            self.assertLess(info['da'], 1e-4)
            # Fix-8 critical assertion: rehydrated trajectory MUST point to main process LIVE sil_grid!
            self.assertIs(planner.trajectory.grid, sil_grid)
        finally:
            planner.shutdown()

    def test_strategy4_target_preempt_cancels_stale_exploration_handover(self):
        cfg, obs, sil_grid = _make_room()
        sil_cfg = dict(cfg['search']['sil_planner'])
        sil_cfg.update(planning_mode='preplan', continuous_handover=True, trajectory_type='bspline')
        planner = SilHandoverPlanner(sil_cfg, use_process_pool=False)
        traj, _ = planner.build_start_trajectory(
            sil_grid, [-1.0, 0.0], [[0.4, 0.0]], height=0.4, max_vel=0.35, max_acc=0.40,
        )
        self.assertIsNotNone(traj)
        planner.start_trajectory(traj, now=10.0, route_tail=[])
        # Submit an exploration handover (no target) once inside handover window
        elapsed_sub = max(0.45, traj.duration - 2.2)
        t_sub = 10.0 + elapsed_sub
        p_sub, _, _ = traj.sample(elapsed_sub)
        self.assertTrue(planner.maybe_submit_handover(t_sub, sil_grid, p_sub, 0.0, 0.4, 0.35, 0.40))
        self.assertFalse(planner.pending_handover['had_candidate'])

        # Target ET10 appears before t_h_abs -> must preempt stale exploration handover immediately!
        preempted = planner.check_target_preempt(t_sub + 0.05, [0.5, 0.6], target_token=1, grid=sil_grid)
        self.assertTrue(preempted)
        self.assertIsNone(planner.pending_handover)
        self.assertIsNone(planner.handover_attempted_traj_id)

    def test_fix3_fix9_defense2_curve_accept_and_tangential_braking_reject(self):
        cfg, obs, sil_grid = _make_room(unknown_col=72)
        sil_cfg = dict(cfg['search']['sil_planner'])
        planner = SilHandoverPlanner(sil_cfg, use_process_pool=False)
        # Safe L-turn B-spline well inside the 4m x 4m room
        traj, _ = planner.build_start_trajectory(
            sil_grid, [-0.8, -0.5], [[0.0, -0.5], [0.0, 0.5]],
            height=0.4, max_vel=0.35, max_acc=0.40,
        )
        self.assertIsNotNone(traj)
        t_mid = traj.duration * 0.4
        p_ref, v_ref, _ = traj.sample(t_mid)
        ok, reason = bspline_cruise_corridor_safe(
            obs, sil_grid, traj, t_mid, p_ref, p_ref, v_ref,
            max_acc=0.40, bounds=[-2.0, -2.0, 2.0, 2.0], fence=2.5, reaction_s=0.10,
        )
        self.assertTrue(ok, f'Expected safe curve, got {reason}')

        # Fix-9: Fast tangential velocity aimed right into the unknown boundary at x=1.60 must be rejected!
        p_near_edge = np.array([1.28, 0.0])  # safe itself, but 0.50 m/s toward +X brakes 0.32m -> hits unknown margin
        self.assertFalse(
            physical_braking_line_allowed(
                obs, p_near_edge, np.array([0.50, 0.0]), max_acc=0.55,
                bounds=[-2.0, -2.0, 2.0, 2.0], fence=2.5, reaction_s=0.10,
            )
        )

    def test_fix10_bundle_contract_aliases_port_and_no_traj_server(self):
        from unittest import mock
        import field_ops
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / '实飞网络配置.env'
            env_path.write_text(
                'DEFAULT_SINGLE_DRONE_ID=7\n'
                'NX_07_IP=192.168.151.207\n'
                'NX_USER=nvidia\n'
                'ROS_DOMAIN_ID=0\n'
                'NAV_WEB_PORT=8172\n',
                encoding='utf-8',
            )
            with mock.patch.object(field_ops.shared, 'network_file', return_value=env_path):
                cfg = field_ops.search_config(aircraft_id=7)
                self.assertEqual(cfg['runtime']['remote_relative'], 'drone_ws/j200_search_exp2_codex')
                self.assertEqual(cfg['runtime']['controller_script'], 'sil_realflight_node.py')
                self.assertEqual(cfg['search']['target'], 'ET10')
                self.assertEqual(cfg['runtime']['web_port'], 8175)

                bundle_path = Path(td) / 'sil_rf_bundle.tar.gz'
                # Verify archive structure without recompressing large model weights.
                with mock.patch.object(Path, 'rglob', return_value=[]):
                    field_ops.bundle(bundle_path)
            with tarfile.open(bundle_path, 'r:gz') as tar:
                names = set(tar.getnames())
                for required in (
                    '配置.json',
                    '部署/deploy_nx.sh',
                    '程序文件/core_shared.py',
                    '程序文件/ego_launch_shared.py',
                    '程序文件/ground_mapping_shared.py',
                    '程序文件/sil_exploration_policy.py',
                    '程序文件/sil_smooth_trajectory.py',
                    '程序文件/sil_core_loader.py',
                    '程序文件/sil_grid_adapter.py',
                    '程序文件/sil_handover_planner.py',
                    '程序文件/sil_realflight_node.py',
                    '程序文件/ego_launch.py',
                    '程序文件/web.html',
                    '程序文件/web_overlay.js',
                ):
                    self.assertIn(required, names, f'Missing required bundle member: {required}')

                # Verify exact SHA-256 match for all 3 Experiment 1 shared aliases (deploy_search_nx.sh gate)
                for src_name, alias in (
                    ('core.py', '程序文件/core_shared.py'),
                    ('ego_launch.py', '程序文件/ego_launch_shared.py'),
                    ('ground_mapping.py', '程序文件/ground_mapping_shared.py'),
                ):
                    expected_sha = hashlib.sha256((_EXP1_RF / '程序文件' / src_name).read_bytes()).hexdigest()
                    bundled_sha = hashlib.sha256(tar.extractfile(alias).read()).hexdigest()
                    self.assertEqual(bundled_sha, expected_sha, f'Alias SHA-256 mismatch for {alias}')

                # Verify map-only ego_launch.py contains NO traj_server Node launch
                ego_src = tar.extractfile('程序文件/ego_launch.py').read().decode('utf-8')
                self.assertNotIn("executable='traj_server'", ego_src)
                self.assertNotIn('executable="traj_server"', ego_src)

                # Verify bundled 配置.json
                bundled_cfg = json.loads(tar.extractfile('配置.json').read().decode('utf-8'))
                self.assertEqual(bundled_cfg['runtime']['remote_relative'], 'drone_ws/j200_search_exp2_codex')
                self.assertEqual(bundled_cfg['runtime']['controller_script'], 'sil_realflight_node.py')
                self.assertEqual(bundled_cfg['search']['target'], 'ET10')
                self.assertEqual(bundled_cfg['runtime']['web_port'], 8175)

    def test_publish_jitter_tracker(self):
        jt = PublishJitterTracker()
        t = 100.0
        for _ in range(50):
            jt.mark(t)
            t += 0.020
        s = jt.summary()
        self.assertEqual(s['n'], 49)
        self.assertLess(s['p99_ms'], 25.0)
        self.assertLess(s['max_ms'], 40.0)

    def test_unified_logical_clock_and_speed_scale_c2_gate(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=78)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 2.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, tail = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.4, 0.0], [1.2, 0.0], [1.2, 1.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        self.assertTrue(len(tail) >= 1)
        planner.start_trajectory(traj, 100.0, tail)
        # Simulate 0.6s soft slowdown time dilation, then scan forward until handover submits
        planner.advance_time_dilation(0.60)
        submitted = False
        for t_log in np.arange(0.5, max(0.6, traj.duration - 0.5), 0.15):
            t_wall = 100.0 + float(t_log) + 0.60
            self.assertAlmostEqual(planner.logical_elapsed(t_wall), float(t_log), places=6)
            p_cur, _, _ = traj.sample(float(t_log))
            if planner.maybe_submit_handover(t_wall, grid, p_cur, 0.0, 0.4, 0.35, 0.40):
                submitted = True
                break
        self.assertTrue(submitted)
        orig_th_abs = planner.pending_handover['t_h_abs']
        # Additional 0.2s slowdown must shift pending t_h_abs identically
        planner.advance_time_dilation(0.20)
        self.assertAlmostEqual(planner.pending_handover['t_h_abs'], orig_th_abs + 0.20, places=6)

        # At shifted commit deadline, speed_scale < 0.98 must reject with HANDOVER_SPEED_SCALED
        t_commit = planner.pending_handover['t_h_abs'] + 0.01
        p_at_h, _, _ = traj.sample(planner.logical_elapsed(t_commit))
        info = planner.try_commit_handover(
            t_commit, grid, p_at_h, 0.0, 0.35, inputs_healthy=True, speed_scale=0.65
        )
        self.assertIsNone(info)
        self.assertGreaterEqual(planner.handover_stats['fallbacks'].get('HANDOVER_SPEED_SCALED', 0), 1)

    def test_tiered_defense2_far_shrink_vs_near_unsafe(self):
        cfg_all, _obs_open, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=78)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 3.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, _ = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[1.2, 0.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        self.assertGreater(traj.duration, 4.0)

        # Inject obstacle ONLY at far end x in [0.95, 1.15] (col 59..63, row 38..42)
        _, obs_far, _ = _make_room(w=80, h=80, origin=(-2.0, -2.0), obstacle_rect=(59, 63, 38, 42), unknown_col=78)
        grid.sync_from_observed_grid(obs_far)
        p0, v0, _ = traj.sample(0.5)
        near_w = compute_near_safety_window_s(v0, 0.40, reaction_s=0.10, map_age_s=0.20, plan_p95_ms=250.0)
        hard_safe, reason, far_shrink = bspline_cruise_corridor_status(
            obs_far, grid, traj, 0.5, p0, p0, v0, 0.40, [-2.0, -2.0, 2.0, 2.0], 3.0,
            reaction_s=0.10, near_window_s=near_w,
        )
        self.assertTrue(hard_safe)
        self.assertEqual(reason, 'SPLINE_FAR_SHRINK')
        self.assertTrue(far_shrink)
        self.assertTrue(spline_horizon_safe(traj, 0.5, near_w))

        # Inject obstacle directly inside near-term window at midpoint of [0.5, 0.5 + near_w]
        p_near, _, _ = traj.sample(0.5 + 0.5 * near_w)
        cx_near = int(round((float(p_near[0]) - (-2.0)) / 0.05))
        _, obs_near, _ = _make_room(
            w=80, h=80, origin=(-2.0, -2.0),
            obstacle_rect=(cx_near - 1, cx_near + 1, 38, 42), unknown_col=78,
        )
        grid.sync_from_observed_grid(obs_near)
        hard_safe2, reason2, far_shrink2 = bspline_cruise_corridor_status(
            obs_near, grid, traj, 0.5, p0, p0, v0, 0.40, [-2.0, -2.0, 2.0, 2.0], 3.0,
            reaction_s=0.10, near_window_s=near_w,
        )
        self.assertFalse(hard_safe2)
        self.assertEqual(reason2, 'SPLINE_NEAR_UNSAFE')
        self.assertFalse(far_shrink2)

    def test_corridor_detour_independent_of_attempt_flag(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=60)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 3.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, _ = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.5, 0.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        planner.start_trajectory(traj, 10.0, [])
        # Simulate normal handover already attempted on this trajectory
        planner.handover_attempted_traj_id = planner.trajectory_id
        self.assertTrue(planner.request_corridor_detour(11.0, grid.version + 1))
        # Advance map version and submit detour
        grid.version += 1
        p1, _, _ = traj.sample(1.0)
        ok = planner.maybe_submit_corridor_detour(
            11.0, grid, p1, 0.0, 0.4, 0.35, 0.40, near_window_s=2.0
        )
        self.assertTrue(ok)
        self.assertEqual(planner.pending_handover['source'], 'corridor_detour')
        self.assertEqual(planner.corridor_detour_stats['submitted'], 1)
        self.assertEqual(planner._target_preempt_count, 0)

    def test_speed_scaled_deferred_retry_and_limit(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=78)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 2.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, tail = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.4, 0.0], [1.2, 0.0], [1.2, 1.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        self.assertTrue(len(tail) >= 1)
        planner.start_trajectory(traj, 100.0, tail)

        # Submit initial handover and reject at commit with speed_scale < 0.98
        submitted = False
        for t_log in np.arange(0.5, max(0.6, traj.duration - 0.5), 0.15):
            t_wall = 100.0 + float(t_log)
            p_cur, _, _ = traj.sample(float(t_log))
            if planner.maybe_submit_handover(t_wall, grid, p_cur, 0.0, 0.4, 0.35, 0.40, speed_scale=1.0):
                submitted = True
                break
        self.assertTrue(submitted)
        t_first_commit = planner.pending_handover['t_h_abs'] + 0.01
        p_h1, _, _ = traj.sample(planner.logical_elapsed(t_first_commit))
        info = planner.try_commit_handover(
            t_first_commit, grid, p_h1, 0.0, 0.35, inputs_healthy=True, speed_scale=0.60
        )
        self.assertIsNone(info)
        # Lock must be released for exactly 1 retry
        self.assertIsNone(planner.handover_attempted_traj_id)
        self.assertEqual(planner._speed_scaled_retry_count, 1)
        self.assertTrue(planner.handover_stats['last'].get('retry_scheduled'))

        # While still scaled, maybe_submit_handover must wait (return False)
        t_wait = t_first_commit + 0.05
        p_wait, _, _ = traj.sample(planner.logical_elapsed(t_wait))
        self.assertFalse(
            planner.maybe_submit_handover(t_wait, grid, p_wait, 0.0, 0.4, 0.35, 0.40, speed_scale=0.70)
        )
        # Still unlocked while waiting for recovery
        self.assertIsNone(planner.handover_attempted_traj_id)

        # Once full speed resumes, retry either submits fresh t_h > old t_h or records NO_WINDOW cleanly
        t_rec = t_first_commit + 0.10
        p_rec, _, _ = traj.sample(planner.logical_elapsed(t_rec))
        retried = planner.maybe_submit_handover(t_rec, grid, p_rec, 0.0, 0.4, 0.35, 0.40, speed_scale=1.0)
        if retried:
            self.assertGreater(planner.pending_handover['t_h_abs'], t_first_commit)
            # If rejected a 2nd time with speed_scale < 0.98, retry_scheduled must be False (max 1 cap)
            t_c2 = planner.pending_handover['t_h_abs'] + 0.01
            p_h2, _, _ = traj.sample(planner.logical_elapsed(t_c2))
            self.assertIsNone(
                planner.try_commit_handover(t_c2, grid, p_h2, 0.0, 0.35, inputs_healthy=True, speed_scale=0.60)
            )
            self.assertFalse(planner.handover_stats['last'].get('retry_scheduled'))
            self.assertEqual(planner.handover_attempted_traj_id, planner.trajectory_id)
        else:
            self.assertGreaterEqual(
                planner.handover_stats['fallbacks'].get('HANDOVER_SPEED_RETRY_NO_WINDOW', 0), 1
            )

    def test_empty_route_separated_from_build_failed(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=80)
        grid.cover[:] = True  # Fully explored room -> SEARCH_EXHAUSTED
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 3.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, _ = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.8, 0.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        planner.start_trajectory(traj, 50.0, [])
        submitted = False
        for t_log in np.arange(0.5, max(0.6, traj.duration - 0.5), 0.15):
            t_wall = 50.0 + float(t_log)
            p_cur, _, _ = traj.sample(float(t_log))
            if planner.maybe_submit_handover(t_wall, grid, p_cur, 0.0, 0.4, 0.35, 0.40, speed_scale=1.0):
                submitted = True
                break
        self.assertTrue(submitted)
        t_commit = planner.pending_handover['t_h_abs'] + 0.01
        p_h, _, _ = traj.sample(planner.logical_elapsed(t_commit))
        self.assertIsNone(
            planner.try_commit_handover(t_commit, grid, p_h, 0.0, 0.35, inputs_healthy=True, speed_scale=1.0)
        )
        fb = planner.handover_stats['fallbacks']
        self.assertEqual(fb.get('HANDOVER_EMPTY_ROUTE', 0), 1)
        self.assertEqual(fb.get('HANDOVER_BUILD_FAILED', 0), 0)
        self.assertEqual(planner.handover_stats['last'].get('plan_reason'), 'SEARCH_EXHAUSTED')

    def test_fuel_atsp_ordered_tour_continuation(self):
        # Open room with tall unknown frontier along x >= +0.8 (col >= 56): PCA splits into multiple clusters
        # so FUEL ATSP produces an ordered tour [vp_1, vp_2, ...] without any ad-hoc second scorer.
        _, _, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=56)
        grid.s['continuous_horizon_m'] = 3.8
        grid.s['fuel_cluster_max_size_m'] = 1.5

        route, reason = grid.plan([-0.6, -0.4])
        self.assertEqual(reason, 'FRONTIER_AND_COVERAGE')
        self.assertIsNotNone(route)
        self.assertEqual(grid.policy.status.get('method'), 'fuel_2d_standoff_atsp')
        self.assertGreaterEqual(len(grid.policy.selected_tour), 2)
        # Every selected tour viewpoint must satisfy hard obstacle/wall ESDF clearance >= 0.25 m
        esdf_obs = grid.esdf_obs()[0]
        for vp in grid.policy.selected_tour:
            self.assertGreaterEqual(float(esdf_obs[vp['cell']]), 0.25 - 1e-6)
        # Total polyline length must stay within continuous_horizon_m
        pts = [np.array([-0.6, -0.4])] + [np.array(pt) for pt in route]
        total_len = sum(float(np.linalg.norm(pts[k] - pts[k - 1])) for k in range(1, len(pts)))
        self.assertLessEqual(total_len, 3.8 + 1e-6)

    def test_target_approach_when_target_in_unknown_space(self):
        # Unknown region starts at x >= +0.8 (col >= 56); place ET10 deep in unknown at (1.4, 0.2)
        _, _, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=56)
        route, reason = grid.plan([-0.8, 0.0], target=[1.4, 0.2])
        self.assertEqual(reason, 'TARGET_APPROACH')
        self.assertIsNotNone(route)
        self.assertTrue(len(route) >= 1)
        end_pt = np.asarray(route[-1], dtype=float)
        # Must move significantly closer to target while staying in known safe space
        self.assertLess(
            float(np.linalg.norm(end_pt - np.array([1.4, 0.2]))),
            float(np.linalg.norm(np.array([-0.8, 0.0]) - np.array([1.4, 0.2]))) - 0.5,
        )
        c_end = grid.cell(end_pt)
        self.assertTrue(grid.inside(c_end) and grid.safe()[c_end])
        self.assertIsNotNone(grid.policy.selected_yaw)

    def test_corridor_detour_does_not_self_supersede_on_map_tick(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=60)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 3.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, _ = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.5, 0.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        planner.start_trajectory(traj, 10.0, [])
        self.assertTrue(planner.request_corridor_detour(11.0, grid.version + 1))
        grid.version += 1
        p1, _, _ = traj.sample(1.0)
        self.assertTrue(
            planner.maybe_submit_corridor_detour(11.0, grid, p1, 0.0, 0.4, 0.35, 0.40, near_window_s=2.0)
        )
        pending_ref = planner.pending_handover
        # Subsequent map tick must NOT cancel the in-flight corridor_detour
        self.assertFalse(planner.request_corridor_detour(11.2, grid.version + 1))
        self.assertIs(planner.pending_handover, pending_ref)
        self.assertEqual(planner.handover_stats['fallbacks'].get('DETOUR_SUPERSEDED', 0), 0)

    def test_handover_fallback_and_no_window_callbacks_and_traj_meta(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=80)
        grid.cover[:] = True
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 3.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        fallbacks = []
        no_windows = []
        planner = SilHandoverPlanner(
            cfg,
            use_process_pool=False,
            on_fallback=fallbacks.append,
            on_no_window=no_windows.append,
        )
        traj, _ = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.8, 0.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        self.assertGreaterEqual(getattr(traj, 'input_points_count', 0), 2)
        self.assertEqual(getattr(traj, 'route_len_in', 0), 1)
        planner.start_trajectory(traj, 50.0, [])

        # Repeated late calls produce one deduplicated NO_WINDOW callback per (traj_id, skip_reason)
        t_late = 50.0 + max(0.4, traj.duration - 0.20)
        p_late, _, _ = traj.sample(planner.logical_elapsed(t_late))
        self.assertFalse(planner.maybe_submit_handover(t_late, grid, p_late, 0.0, 0.4, 0.35, 0.40))
        self.assertFalse(planner.maybe_submit_handover(t_late + 0.05, grid, p_late, 0.0, 0.4, 0.35, 0.40))
        self.assertEqual(len(no_windows), 1)
        self.assertEqual(no_windows[0]['traj_id'], 1)
        self.assertEqual(no_windows[0]['skip_reason'], 'NO_HIGH_SPEED_WINDOW')
        self.assertIn('remaining_s', no_windows[0])

        # Submit with enough window and confirm on_fallback fires cleanly
        planner2 = SilHandoverPlanner(cfg, use_process_pool=False, on_fallback=fallbacks.append)
        traj2, _ = planner2.build_start_trajectory(grid, [-1.2, 0.0], [[0.8, 0.0]], 0.4, 0.35, 0.40)
        planner2.start_trajectory(traj2, 60.0, [])
        submitted = False
        for t_log in np.arange(0.5, max(0.6, traj2.duration - 0.5), 0.15):
            t_wall = 60.0 + float(t_log)
            p_cur, _, _ = traj2.sample(float(t_log))
            if planner2.maybe_submit_handover(t_wall, grid, p_cur, 0.0, 0.4, 0.35, 0.40):
                submitted = True
                break
        self.assertTrue(submitted)
        t_commit = planner2.pending_handover['t_h_abs'] + 0.01
        p_h, _, _ = traj2.sample(planner2.logical_elapsed(t_commit))
        self.assertIsNone(planner2.try_commit_handover(t_commit, grid, p_h, 0.0, 0.35))
        self.assertEqual(len(fallbacks), 1)
        self.assertEqual(fallbacks[0]['reason'], 'HANDOVER_EMPTY_ROUTE')
        self.assertEqual(fallbacks[0]['old_traj_id'], 1)
        self.assertEqual(fallbacks[0]['source'], 'explore_preplan')
        self.assertEqual(fallbacks[0]['plan_reason'], 'SEARCH_EXHAUSTED')
        self.assertIn('remaining_s', fallbacks[0])
        self.assertIn('build_ms', fallbacks[0])

    def test_target_approach_rejects_zero_progress_and_wall_oscillation(self):
        _, _, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=56)
        # Aircraft already at the safe boundary next to unknown (x=0.45) -> no meaningful progress possible
        route_zero, reason_zero = grid.plan([0.45, 0.0], target=[1.4, 0.0])
        self.assertIsNone(route_zero)
        self.assertEqual(reason_zero, 'TARGET_ROUTE_UNKNOWN')

        # Approach from farther away succeeds and records approach history
        route1, reason1 = grid.plan([-0.8, 0.0], target=[1.4, 0.0])
        self.assertEqual(reason1, 'TARGET_APPROACH')
        self.assertIsNotNone(route1)
        self.assertEqual(len(grid._target_approach_history), 1)

        # Spawn payload preserves approach history
        grid2 = RealFlightSilGrid.from_worker_payload(grid.to_worker_payload())
        self.assertEqual(len(grid2._target_approach_history), 1)

        # Once that boundary point is visited and no closer safe cell opened, back off & let frontier run
        grid2.visit(route1[-1])
        route_osc, reason_osc = grid2.plan([-0.6, 0.0], target=[1.4, 0.0])
        self.assertIsNone(route_osc)
        self.assertEqual(reason_osc, 'TARGET_ROUTE_UNKNOWN')

        # Advancing the map closer toward the target unlocks TARGET_APPROACH again
        grid2.g[56:64, :] = 0
        grid2._obs_safe_mask_in_sil = None
        grid2.version += 1
        route_new, reason_new = grid2.plan([-0.6, 0.0], target=[1.4, 0.0])
        self.assertEqual(reason_new, 'TARGET_APPROACH')
        self.assertIsNotNone(route_new)

    def test_early_invalidation_of_stale_completed_corridor_detour(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=60)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 3.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, _ = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.5, 0.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        planner.start_trajectory(traj, 10.0, [])
        self.assertTrue(planner.request_corridor_detour(11.0, grid.version + 1))
        grid.version += 1
        p1, _, _ = traj.sample(1.0)
        self.assertTrue(
            planner.maybe_submit_corridor_detour(11.0, grid, p1, 0.0, 0.4, 0.35, 0.40, near_window_s=2.0)
        )
        cand = planner.pending_handover
        self.assertIsNotNone(cand)
        self.assertGreater(cand['t_h_abs'], 11.1)

        # Live map shrinks over the completed detour trajectory BEFORE t_h_abs arrives
        detour_end = np.asarray(cand['sync_result']['traj_payload']['end'], dtype=float)
        ex, ey = grid.cell(detour_end)
        grid.g[max(0, ex - 2):ex + 3, max(0, ey - 2):ey + 3] = 1
        grid.version += 1

        t_before = cand['t_h_abs'] - 0.15
        p_b, _, _ = traj.sample(planner.logical_elapsed(t_before))
        self.assertIsNone(planner.try_commit_handover(t_before, grid, p_b, 0.0, 0.35))
        self.assertIsNone(planner.pending_handover)
        self.assertEqual(planner.handover_stats['fallbacks'].get('HANDOVER_MAP_UNSAFE'), 1)
        self.assertTrue(planner.handover_stats['last'].get('early_check'))

    def test_resolve_active_target_hint_ttl_and_pure_exploration(self):
        hint = {'point': [1.25, -0.5]}
        pt, tok = resolve_active_target_hint(hint, 10.0, 4, 11.5, pure_exploration=False, ttl_s=2.0)
        self.assertEqual(pt, [1.25, -0.5])
        self.assertEqual(tok, 4)
        self.assertEqual(
            resolve_active_target_hint(hint, 10.0, 4, 12.1, pure_exploration=False, ttl_s=2.0),
            (None, None),
        )
        self.assertEqual(
            resolve_active_target_hint(hint, 10.0, 4, 9.5, pure_exploration=False, ttl_s=2.0),
            (None, None),
        )
        self.assertEqual(
            resolve_active_target_hint(hint, 10.0, 4, 11.0, pure_exploration=True, ttl_s=2.0),
            (None, None),
        )
        self.assertEqual(
            resolve_active_target_hint(None, 10.0, 4, 11.0, pure_exploration=False, ttl_s=2.0),
            (None, None),
        )

    def test_fuel_hard_esdf_clearance_and_no_corner_string_pull(self):
        # Place an obstacle block right in front of the unknown frontier so greedy string-pulling
        # would hug its 0 cm corner; FUEL + ESDF-weighted A* without string-pull must stay centered.
        _, _, grid = _make_room(
            w=80, h=80, origin=(-2.0, -2.0), obstacle_rect=(36, 42, 34, 46), unknown_col=62
        )
        route, reason = grid.plan([-0.8, 0.0])
        self.assertEqual(reason, 'FRONTIER_AND_COVERAGE')
        self.assertIsNotNone(route)
        esdf_obs = grid.esdf_obs()[0]
        # Selected viewpoint must respect hard esdf_obs >= 0.25 m and outer boundary clearance >= 0.50 m
        dest_cell = grid.cell(grid.policy.selected)
        self.assertGreaterEqual(float(esdf_obs[dest_cell]), 0.25 - 1e-6)
        self.assertGreaterEqual(float(grid.policy.status.get('selected_bound_clr_m', 0.0)), 0.50 - 1e-6)
        # Stand-off distance should be well away from the unknown frontier wall
        self.assertGreaterEqual(float(grid.policy.status.get('selected_standoff_m', 0.0)), 0.95)
        # Intermediate waypoints from uniform downsampling must stay away from the 0 cm obstacle corner
        for pt in route:
            c = grid.cell(pt)
            self.assertGreaterEqual(float(esdf_obs[c]), 0.15 - 1e-6)

    def test_inflation_band_escape_recovers_from_occupied_edge_without_crossing_unknown(self):
        _, obs, grid = _make_room(
            w=80, h=80, origin=(-2.0, -2.0), obstacle_rect=(45, 50, 30, 50), unknown_col=68
        )
        # Cell (45, 40) is 1 cell inside g == 1 inflation band; x = 0.275, y = 0.025
        p_edge = grid.point((45, 40))
        self.assertEqual(grid.g[45, 40], 1)
        self.assertFalse(grid.safe()[45, 40])
        # Fix-11 strict nearest_safe must keep returning None inside g == 1
        self.assertIsNone(grid.nearest_safe(p_edge, max_dist=0.55))
        self.assertIsNone(grid.nearest_safe(p_edge, max_dist=0.55, obs_grid=obs))
        # HITL opt-in escape recovers a safe point with >= 0.10m clearance without crossing unknown
        esc = grid.find_inflation_band_escape(p_edge, max_dist=0.55)
        self.assertIsNotNone(esc)
        ec = grid.cell(esc)
        self.assertTrue(grid.inside(ec) and grid.safe()[ec])
        self.assertLessEqual(float(np.linalg.norm(esc - p_edge)), 0.55 + 1e-6)
        clr_px = cv2.distanceTransform(grid.safe().astype('uint8'), cv2.DIST_L2, 3)
        self.assertGreaterEqual(float(clr_px[ec]) * grid.res, 0.10)
        # Must return None when starting in unknown (-1) or already-safe space
        self.assertIsNone(grid.find_inflation_band_escape([1.6, 0.0], max_dist=0.55))
        self.assertIsNone(grid.find_inflation_band_escape([-0.8, 0.0], max_dist=0.55))

    def test_no_safe_connected_space_does_not_pollute_plan_ms_history(self):
        cfg_all, _obs, grid = _make_room(
            w=80, h=80, origin=(-2.0, -2.0), obstacle_rect=(45, 50, 30, 50), unknown_col=68
        )
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        planner.plan_ms_history.extend([180.0, 210.0])
        p_edge = grid.point((45, 40))
        self.assertTrue(planner.submit_route_plan(grid, p_edge, None))
        polled = planner.poll_route_plan()
        self.assertIsNotNone(polled)
        res, _ = polled
        self.assertEqual(res['reason'], 'NO_SAFE_CONNECTED_SPACE')
        self.assertEqual(list(planner.plan_ms_history), [180.0, 210.0])

    def test_route_continuation_bspline_uses_graded_heading_limits(self):
        cfg_all, _obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=56)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'handover_max_heading_deg': 40.0,
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, _ = planner.build_start_trajectory(grid, [-1.0, 0.0], [[0.2, 0.0]], 0.4, 0.35, 0.40)
        self.assertIsNotNone(traj)
        max_h_rc, _ = planner.heading_limits(traj, {'source': 'route_continuation', 'v_h': [0.5, 0.0, 0.0]})
        self.assertAlmostEqual(max_h_rc, math.radians(70.0), places=5)
        max_h_other, _ = planner.heading_limits(traj, {'source': 'other_unknown', 'v_h': [0.5, 0.0, 0.0]})
        self.assertAlmostEqual(max_h_other, math.radians(40.0), places=5)
        bez_traj = type('BezStub', (), {'trajectory_type': 'bezier'})()
        max_h_bez, _ = planner.heading_limits(bez_traj, {'source': 'route_continuation', 'v_h': [0.5, 0.0, 0.0]})
        self.assertAlmostEqual(max_h_bez, math.radians(40.0), places=5)

    def test_plan_a_decoupled_corridor_retry_and_heading_gate(self):
        # 1. Corridor status must not false-trip on tangential braking line when near-window spline is safe
        cfg_all, obs, grid = _make_room(w=80, h=80, origin=(-2.0, -2.0), unknown_col=78)
        cfg = {
            **cfg_all['search']['sil_planner'],
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'continuous_horizon_m': 2.0,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
            'handover_retry_cooldown_s': 0.20,
        }
        planner = SilHandoverPlanner(cfg, use_process_pool=False)
        traj, tail = planner.build_start_trajectory(
            grid, [-1.2, 0.0], [[0.4, 0.0], [1.2, 0.0], [1.2, 1.0]], 0.4, 0.35, 0.40
        )
        self.assertIsNotNone(traj)
        p0, _, _ = traj.sample(0.2)
        # Velocity pointing straight toward wall outside bounds, while spline itself is safe
        hard_safe, reason, _ = bspline_cruise_corridor_status(
            obs, grid, traj, 0.2, p0, p0, np.array([0.0, -5.0, 0.0]), 0.40,
            [-2.0, -2.0, 2.0, 2.0], 3.0, reaction_s=0.10, near_window_s=1.25,
        )
        self.assertTrue(hard_safe)
        self.assertEqual(reason, 'OK')

        # 2. Failed handover on a trajectory must allow retry after cooldown (no permanent single-attempt lock)
        planner.start_trajectory(traj, 100.0, tail)
        submitted = False
        for t_log in np.arange(0.5, max(0.6, traj.duration - 0.5), 0.15):
            t_wall = 100.0 + float(t_log)
            p_cur, _, _ = traj.sample(float(t_log))
            if planner.maybe_submit_handover(t_wall, grid, p_cur, 0.0, 0.4, 0.35, 0.40):
                submitted = True
                break
        self.assertTrue(submitted)
        t_c1 = planner.pending_handover['t_h_abs'] + 0.01
        # Force Gate 5 HANDOVER_TRACK_ERR rejection by passing far-off live_pos
        self.assertIsNone(
            planner.try_commit_handover(t_c1, grid, np.array([1.8, 1.8, 0.4]), 0.0, 0.35, inputs_healthy=True)
        )
        self.assertGreaterEqual(planner.handover_stats['fallbacks'].get('HANDOVER_TRACK_ERR', 0), 1)
        # During cooldown, submit is blocked
        p_cd, _, _ = traj.sample(planner.logical_elapsed(t_c1 + 0.05))
        self.assertFalse(planner.maybe_submit_handover(t_c1 + 0.05, grid, p_cd, 0.0, 0.4, 0.35, 0.40))
        # After cooldown, same trajectory can submit and commit even with large yaw offset (Gate 8 decoupled)
        t_retry = t_c1 + 0.25
        if planner.logical_elapsed(t_retry) < traj.duration - 0.45:
            p_r, _, _ = traj.sample(planner.logical_elapsed(t_retry))
            ok_retry = planner.maybe_submit_handover(t_retry, grid, p_r, math.pi, 0.4, 0.35, 0.40)
            self.assertTrue(ok_retry)
            t_c2 = planner.pending_handover['t_h_abs'] + 0.01
            p_h2, _, _ = traj.sample(planner.logical_elapsed(t_c2))
            committed = planner.try_commit_handover(
                t_c2, grid, p_h2, math.pi, 0.35, inputs_healthy=True
            )
            self.assertIsNotNone(committed)

    def test_fuel_no_midflight_backtrack_with_wall_and_forward_frontier(self):
        # 120x120 room ([-1.0, -1.0, 5.0, 5.0], res=0.05) mimicking 003819 backtracking scene:
        # interior vertical wall x in [0.9, 1.3], y in [0.2, 3.8], drone at (1.5, 4.4) heading EAST.
        w, h = 120, 120
        rows = []
        for ry in range(h):
            line = []
            for cx in range(w):
                if cx >= 84:  # x >= 3.2: large forward unknown region to the EAST
                    line.append('?')
                elif 38 <= cx <= 45 and 24 <= ry <= 95:  # x in [0.9,1.3], y in [0.2,3.8]
                    line.append('#')
                elif 24 <= cx <= 33 and 50 <= ry <= 63:  # x in [0.2,0.7], y in [1.5,2.2] small west pocket
                    line.append('?')
                else:
                    line.append('.')
            rows.append(''.join(line))
        view = {
            'resolution': 0.05,
            'height': 1.0,
            'inflation': 0.15,
            'search_grid': {
                'collision_model': 'inflated_center_v2',
                'memory_model': 'persistent_session_v1',
                'observation_model': 'centre_free_probability_v1',
                'revision': 'rev-bt',
                'stamp': 10.0,
                'origin': [-1.0, -1.0],
                'rows': rows,
            },
        }
        obs = ObservedGrid(view, 'rev-bt', 1.0, 0.15, 10.05)
        cfg = json.loads((_ROOT / '配置.json').read_text(encoding='utf-8'))
        sil_cfg = dict(cfg['search']['sil_planner'])

        for pure_mode in (True, False):
            grid_settings = {
                **sil_cfg,
                'resolution': 0.05,
                'bounds_m': [-1.0, -1.0, 5.0, 5.0],
                'continuous_horizon_m': 3.8,
                'max_vel': 0.50,
                'pure_exploration_mode': pure_mode,
            }
            grid = RealFlightSilGrid(grid_settings, height=1.0, body_radius=0.20)
            grid.sync_from_observed_grid(obs)
            grid.heading_hint = 0.0  # flying EAST

            t0 = time.monotonic()
            route, reason = grid.plan([1.5, 4.4])
            elapsed_s = time.monotonic() - t0
            self.assertEqual(reason, 'FRONTIER_AND_COVERAGE')
            self.assertIsNotNone(route)
            self.assertGreater(
                float(grid.policy.selected[0]),
                1.5,
                f'Expected forward EAST viewpoint (pure={pure_mode}), got {grid.policy.selected}',
            )
            self.assertLess(elapsed_s, 0.25, f'plan() too slow in pure={pure_mode}: {elapsed_s:.3f}s')

    def test_tour_vp2_skips_sharp_uturn(self):
        # 80x80 room ([-2.0, -2.0, 2.0, 2.0]): one frontier to the EAST (cx>=72) and one to the WEST (cx<=7).
        # Drone at [0.0, 0.0] heading EAST -> tour[0] goes EAST, tour[1] goes WEST (~180 deg U-turn).
        w, h = 80, 80
        rows = []
        for ry in range(h):
            line = []
            for cx in range(w):
                if (cx >= 72 or cx <= 7) and 34 <= ry <= 46:
                    line.append('?')
                else:
                    line.append('.')
            rows.append(''.join(line))
        view = {
            'resolution': 0.05,
            'height': 1.0,
            'inflation': 0.15,
            'search_grid': {
                'collision_model': 'inflated_center_v2',
                'memory_model': 'persistent_session_v1',
                'observation_model': 'centre_free_probability_v1',
                'revision': 'rev-uturn',
                'stamp': 10.0,
                'origin': [-2.0, -2.0],
                'rows': rows,
            },
        }
        obs = ObservedGrid(view, 'rev-uturn', 1.0, 0.15, 10.05)
        cfg = json.loads((_ROOT / '配置.json').read_text(encoding='utf-8'))
        sil_cfg = dict(cfg['search']['sil_planner'])
        grid_settings = {
            **sil_cfg,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
            'continuous_horizon_m': 4.5,
            'pure_exploration_mode': True,
        }
        grid = RealFlightSilGrid(grid_settings, height=1.0, body_radius=0.20)
        grid.sync_from_observed_grid(obs)
        grid.heading_hint = 0.0

        route, reason = grid.plan([0.0, 0.0])
        self.assertEqual(reason, 'FRONTIER_AND_COVERAGE')
        self.assertIsNotNone(route)
        self.assertEqual(len(grid.policy.selected_tour), 2)
        self.assertGreater(float(grid.policy.selected[0]), 0.0)
        # Hairpin ~180 deg U-turn to tour[1] must NOT be appended onto single trajectory.
        self.assertIsNone(grid.policy.status.get('tour_continued_vp2'))


if __name__ == '__main__':
    unittest.main()
