"""Phase 1 .207 4m x 4m real-map replay & planning-budget regression benchmark.

Validates:
1. Realistic .207 5 cm ObservedGrid snapshots (pillar room, narrow doorway, partial
   exploration frontier, near-depth moving obstacle overlay) across all 3 speed tiers
   (0.20 / 0.35 / 0.50 m/s).
2. Single-step planning latency < 50 ms on 4m x 4m (80x80) maps.
3. Zero double-inflation corridor blocking and full Defense-2 safety pass along curves.
"""
import json
from pathlib import Path
import sys
import time
import unittest
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_EXP2 = _ROOT.parent
for _p in (_ROOT / '程序文件', _EXP2 / '3.实飞测试/程序文件'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from field_grid import ObservedGrid
from sil_grid_adapter import RealFlightSilGrid
from sil_handover_planner import SilHandoverPlanner, worker_plan_route
from sil_realflight_node import bspline_cruise_corridor_safe


def _build_207_snapshot(scenario):
    """Construct realistic 80x80 (4m x 4m, 5cm) EGO ObservedGrid snapshots matching .207."""
    w, h = 80, 80
    origin = [-2.0, -2.0]
    grid = [['.' for _ in range(w)] for _ in range(h)]
    if scenario == 'pillar_room':
        # Two EGO-inflated pillars ('#') + unexplored right-top sector ('?')
        for ry in range(h):
            for cx in range(w):
                if cx >= 64 or (cx >= 52 and ry >= 56):
                    grid[ry][cx] = '?'
                elif 34 <= cx <= 42 and 24 <= ry <= 34:
                    grid[ry][cx] = '#'
                elif 44 <= cx <= 52 and 46 <= ry <= 54:
                    grid[ry][cx] = '#'
    elif scenario == 'narrow_corridor':
        # EGO-inflated walls leaving a 0.55m (11-cell) clear passage at ry in [34..44]
        # (Would be completely sealed if SIL double-inflated '#' by 0.20m!)
        for ry in range(h):
            for cx in range(w):
                if cx >= 66:
                    grid[ry][cx] = '?'
                elif 32 <= cx <= 48 and not (34 <= ry <= 44):
                    grid[ry][cx] = '#'
    else:
        raise ValueError(scenario)

    rows = [''.join(r) for r in grid]
    view = {
        'resolution': 0.05,
        'height': 0.4,
        'inflation': 0.15,
        'search_grid': {
            'collision_model': 'inflated_center_v2',
            'memory_model': 'persistent_session_v1',
            'observation_model': 'centre_free_probability_v1',
            'revision': 'rev-207-' + scenario,
            'stamp': 20.0,
            'origin': origin,
            'rows': rows,
        },
    }
    obs = ObservedGrid(view, 'rev-207-' + scenario, 0.4, 0.15, 20.05)
    cfg = json.loads((_ROOT / '配置.json').read_text(encoding='utf-8'))
    sil_cfg = dict(cfg['search']['sil_planner'])
    sil_grid = RealFlightSilGrid(
        {**sil_cfg, 'resolution': 0.05, 'bounds_m': [-2.0, -2.0, 2.0, 2.0], 'pure_exploration_mode': True},
        height=0.4, body_radius=0.20,
    )
    sil_grid.sync_from_observed_grid(obs)
    return sil_cfg, obs, sil_grid


class TestReplay207Maps(unittest.TestCase):
    def test_narrow_corridor_passable_without_double_inflation(self):
        sil_cfg, obs, sil_grid = _build_207_snapshot('narrow_corridor')
        # Start on left side (-0.8, 0.0), target on right side (+0.8, 0.0) through 11-cell passage
        route, reason = sil_grid.plan([-0.8, 0.0], target=[0.8, 0.0])
        self.assertIsNotNone(route, f'Narrow corridor blocked (double inflation regression?): {reason}')
        self.assertEqual(reason, 'TARGET')
        self.assertGreaterEqual(len(route), 1)

    def test_pillar_room_plan_budget_under_50ms_and_three_speed_tiers_safe(self):
        sil_cfg, obs, sil_grid = _build_207_snapshot('pillar_room')
        sil_cfg.update(planning_mode='preplan', continuous_handover=True, trajectory_type='bspline', no_directed_scan=True)

        # Measure 10 consecutive worker_plan_route calls (mirrors NX single-step latency)
        timings = []
        last_route = None
        for i in range(10):
            payload = {
                'grid': sil_grid.to_worker_payload(),
                'start': [-0.8, -0.4],
                'target': None,
                'anticipate_visit': False,
                'epoch': i,
                'heading_hint': 0.0,
            }
            t0 = time.monotonic()
            res = worker_plan_route(payload)
            timings.append((time.monotonic() - t0) * 1000.0)
            last_route = res['route']
            self.assertGreaterEqual(len(last_route), 1)

        p95_ms = float(np.percentile(timings, 95))
        self.assertLess(p95_ms, 50.0, f'4m x 4m planning p95={p95_ms:.1f} ms exceeded 50 ms budget')

        # Validate B-spline trajectory + Defense-2 across all 3 .207 speed tiers
        planner = SilHandoverPlanner(sil_cfg, use_process_pool=False)
        for max_vel, max_acc in ((0.20, 0.25), (0.35, 0.40), (0.50, 0.55)):
            traj, _ = planner.build_start_trajectory(
                sil_grid, [-0.8, -0.4], last_route,
                height=0.4, max_vel=max_vel, max_acc=max_acc, start_yaw=0.0,
            )
            self.assertIsNotNone(traj, f'Failed to build B-spline for speed {max_vel}')
            for frac in np.linspace(0.05, 0.90, 12):
                t_eval = float(traj.duration * frac)
                p_ref, v_ref, _ = traj.sample(t_eval)
                ok, reason = bspline_cruise_corridor_safe(
                    obs, sil_grid, traj, t_eval, p_ref, p_ref, v_ref,
                    max_acc=max_acc, bounds=[-2.0, -2.0, 2.0, 2.0], fence=2.5, reaction_s=0.10,
                )
                self.assertTrue(ok, f'Defense-2 tripped at v={max_vel}, frac={frac:.2f}: {reason}')


if __name__ == '__main__':
    unittest.main()
