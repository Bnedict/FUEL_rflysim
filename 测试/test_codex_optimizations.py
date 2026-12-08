"""CX8-1.1 CX8-1.2 CX8-2.1 CX8-2.2 CX8-2.3 CX8-3.1 CX8-3.2."""
import ast
import itertools
import tempfile
import copy
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'程序文件'), str(ROOT.parent/'3.实飞测试/程序文件')]
from sil_realflight_node import trajectory_yaw_reference
from sil_view_refinement import layered_selection
from sil_yaw_trajectory import YawTrajectory, build_yaw_trajectory, yaw_join_errors, reached_view_targets
from sil_grid_adapter import route_view_targets
from sil_handover_planner import SilHandoverPlanner, worker_plan_route, hydrate_trajectory, serialize_trajectory
from test_replay_207_maps import _build_207_snapshot
from test_sil_handover_rf import _make_room


class StraightPosition:
    def __init__(self, duration=12.0, heading=0.0):
        self.duration = duration
        self.direction = np.array([math.cos(heading), math.sin(heading), 0.0])
        self.end = self.direction + [0.0, 0.0, 0.4]

    def sample(self, elapsed):
        t = float(np.clip(elapsed, 0.0, self.duration))
        return (self.direction*t/self.duration + [0.0, 0.0, 0.4],
                self.direction/self.duration, np.zeros(3))


YAW = {'enabled': True, 'max_rate_rad_s': 0.65, 'max_acc_rad_s2': 0.8, 'segments': 10}


class TestLocalRefinement(unittest.TestCase):
    def test_layered_dynamic_program_matches_exhaustive_and_keeps_baseline(self):
        layers = [[{'id': i*3+j} for j in range(3)] for i in range(3)]
        rng = np.random.default_rng(12)
        weights = rng.uniform(0.1, 8.0, (11, 11))
        terminal = {'id': 9}
        def cost(a, b):
            return float(weights[10 if a is None else a['id'], b['id']])
        order, value = layered_selection(layers, cost, terminal)
        def total(indices):
            selected = [layer[i] for layer, i in zip(layers, indices)]
            return cost(None, selected[0]) + sum(cost(a,b) for a,b in zip(selected,selected[1:])) + cost(selected[-1], terminal)
        self.assertAlmostEqual(value, min(total(indices) for indices in itertools.product(range(3), repeat=3)))
        self.assertAlmostEqual(value, total(order))
        self.assertLessEqual(value, total([0, 0, 0]))

    def test_disconnected_combination_and_single_layer(self):
        with self.assertRaises(ValueError):
            layered_selection([[1, 2]], lambda a,b: math.inf)
        indices, value = layered_selection([[3, 1, 2]], lambda a,b: b)
        self.assertEqual(indices, [1])
        self.assertEqual(value, 1)

    def test_real_map_refinement_is_bounded_and_cost_does_not_increase(self):
        _, _, grid = _build_207_snapshot('pillar_room')
        grid.s['local_view_refinement'] = {'enabled': True, 'budget_ms': 1000,
                                         'max_frontiers': 3, 'max_viewpoints_per_frontier': 3, 'min_gain_ratio': .8}
        route, reason = grid.plan([-0.8, -0.4])
        self.assertTrue(route, reason)
        status = grid.policy.status['local_refinement']
        self.assertIn(status['reason'], ('IMPROVED', 'UNCHANGED'))
        self.assertLessEqual(len(status['candidates']), 3)
        self.assertTrue(all(1 <= n <= 3 for n in status['candidates']))
        self.assertLessEqual(status['edges'], 24)
        self.assertLessEqual(status['cost_after_s'], status['cost_before_s'] + 1e-8)
        self.assertTrue(all(grid.safe()[vp['cell']] for vp in grid.policy.selected_tour))

    def test_refinement_selects_better_real_safe_positions(self):
        _, _, grid = _make_room()
        policy = grid.policy
        grid.s['local_view_refinement'] = {'enabled': True, 'budget_ms': 1000}
        origin = np.array([-.8,-.4])
        def vp(point, index):
            point = np.array(point,dtype=float)
            return {'point':point,'cell':grid.cell(point),'cluster_index':index,'gain':10.0,
                    'best_yaw':0.0,'distance':float(np.linalg.norm(point-origin))}
        representatives = [vp([.3,0],0),vp([.3,.8],1),vp([-.5,.8],2)]
        alternatives = [[representatives[0],vp([-.3,.3],0)],
                        [representatives[1],vp([-.3,.7],1)], [representatives[2]]]
        for a,b in zip(representatives,representatives[1:]):
            policy._tour_path_lengths[a['cell'],b['cell']] = float(np.linalg.norm(a['point']-b['point']))
        with mock.patch.object(policy,'_sample_cluster_viewpoint',side_effect=alternatives):
            result, info = policy._refine_local_tour(grid,origin,None,grid.safe(),grid.esdf_obs()[0],
                                                   [None]*3,representatives,None,None)
        self.assertTrue(info['applied'])
        self.assertLess(info['cost_after_s'],info['cost_before_s'])
        self.assertTrue(all(grid.safe()[item['cell']] for item in result))

    def test_budget_falls_back_without_changing_global_tour(self):
        _, _, grid = _build_207_snapshot('pillar_room')
        grid.s['local_view_refinement'] = {'enabled': True, 'budget_ms': 1.0}
        # The global planner runs normally; only the refinement deadline expires.
        original = grid.policy._refine_local_tour
        def expire(*args, **kwargs):
            with mock.patch('sil_exploration_policy.time.perf_counter', side_effect=[0.0, 1.0, 1.0]):
                return original(*args, **kwargs)
        with mock.patch.object(grid.policy, '_refine_local_tour', side_effect=expire):
            route, reason = grid.plan([-0.8, -0.4])
        self.assertTrue(route, reason)
        self.assertEqual(grid.policy.status['local_refinement']['reason'], 'BUDGET')

    def test_route_anchors_exclude_clipped_viewpoint_and_keep_chained_yaws(self):
        views = [{'point':[1,0], 'best_yaw':1.0}, {'point':[2,0], 'best_yaw':2.0}]
        short = route_view_targets([[0,0], [.5,0]], views)
        self.assertEqual(short, [])
        both = route_view_targets([[0,0], [1,0], [2,0]], views)
        self.assertEqual([x['yaw'] for x in both], [1.0, 2.0])
        self.assertLess(both[0]['route_s'], both[1]['route_s'])


class TestYawSpline(unittest.TestCase):
    def test_observation_yaw_is_reached_with_global_limits(self):
        position = StraightPosition()
        curve = build_yaw_trajectory(position, [0,0,0], [{'point':[1,0], 'yaw':math.pi/2}], YAW)
        self.assertEqual(curve.target_fraction, 1.0)
        np.testing.assert_allclose(curve.sample(0), [0,0,0], atol=1e-10)
        np.testing.assert_allclose(curve.sample(position.duration), [math.pi/2,0,0], atol=1e-10)
        self.assertLessEqual(curve.bounds()[0], .65 + 1e-7)
        self.assertLessEqual(curve.bounds()[1], .8 + 1e-7)
        for t in np.linspace(0, position.duration, 301):
            _, rate, acceleration = curve.sample(t)
            self.assertLessEqual(abs(rate), .65 + 1e-7)
            self.assertLessEqual(abs(acceleration), .8 + 1e-7)

    def test_wrap_uses_short_turn_and_no_two_pi_jump(self):
        position = StraightPosition(12.0, math.pi)
        curve = build_yaw_trajectory(position, [math.pi-.1,0,0],
                                     [{'point':position.end[:2], 'yaw':-math.pi+.1}], YAW)
        samples = [curve.sample(t)[0] for t in np.linspace(0, 12, 101)]
        self.assertLess(max(samples)-min(samples), .3)
        self.assertAlmostEqual(curve.sample(12)[0], math.pi+.1)

    def test_short_duration_softens_yaw_without_retiming_position(self):
        position = StraightPosition(.2)
        curve = build_yaw_trajectory(position, [0,0,0], [{'point':[1,0], 'yaw':math.pi}], YAW)
        self.assertLess(curve.target_fraction, 1.0)
        self.assertAlmostEqual(curve.duration, position.duration)
        self.assertLessEqual(curve.bounds()[0], .65 + 1e-7)

    def test_c2_boundary_and_payload_roundtrip(self):
        old = build_yaw_trajectory(StraightPosition(), [0,0,0], [{'point':[1,0], 'yaw':1.0}], YAW)
        boundary = old.sample(4.0)
        new = build_yaw_trajectory(StraightPosition(), boundary, [], YAW)
        np.testing.assert_allclose(yaw_join_errors(old,4,new), [0,0,0], atol=1e-9)
        restored = YawTrajectory.from_payload(json.loads(json.dumps(new.payload())))
        for t in [0, 1, 5, 12]:
            np.testing.assert_allclose(new.sample(t), restored.sample(t), atol=1e-12)

    def test_truncated_position_does_not_use_unreached_anchor(self):
        position = StraightPosition()
        targets = [{'point':[2,0], 'yaw':math.pi}]
        self.assertEqual(reached_view_targets(position, targets), [])
        curve = build_yaw_trajectory(position,[0,0,0],targets,YAW)
        self.assertAlmostEqual(curve.sample(12)[0], 0.0)

    def test_actual_command_uses_observation_yaw_and_stale_pose_guard(self):
        position = StraightPosition()
        position.yaw_trajectory = build_yaw_trajectory(position,[0,0,0],[{'point':[1,0],'yaw':1.0}],YAW)
        previous = position.yaw_trajectory.sample(11.98)[0]
        command, rate, acceleration, limited = trajectory_yaw_reference(position,12,1.0,previous,.02,.01)
        self.assertAlmostEqual(command,1.0)
        self.assertFalse(limited)
        held = trajectory_yaw_reference(position,12,0.0,0.0,.02,.4)
        self.assertEqual(held[0],0.0)
        self.assertTrue(held[3])

    def test_disabled_and_invalid_boundary(self):
        self.assertIsNone(build_yaw_trajectory(StraightPosition(),[0,0,0],[],{'enabled':False}))

    def test_brisk_turns_do_not_collapse_to_ten_percent_or_reverse(self):
        # Previously 45 deg / 2.5s and 180 deg / 6.0s collapsed to target_fraction=0.10.
        c45 = build_yaw_trajectory(StraightPosition(2.5, math.radians(45.0)), [0.0, 0.0, 0.0], [], YAW)
        self.assertGreaterEqual(c45.target_fraction, 0.9)
        self.assertGreaterEqual(math.degrees(c45.sample(2.5)[0]), 40.0)
        self.assertLessEqual(c45.bounds()[0], 0.65 + 1e-7)
        self.assertLessEqual(c45.bounds()[1], 0.8 + 1e-7)

        c180 = build_yaw_trajectory(StraightPosition(6.0, math.pi), [0.0, 0.0, 0.0], [], YAW)
        self.assertGreaterEqual(c180.target_fraction, 0.65)
        self.assertGreaterEqual(math.degrees(c180.sample(6.0)[0]), 115.0)
        c180_t4 = build_yaw_trajectory(
            StraightPosition(6.0, math.pi), [0.0, 0.0, 0.0], [],
            {'enabled': True, 'max_rate_rad_s': 1.2, 'max_acc_rad_s2': 2.0, 'segments': 10},
        )
        self.assertEqual(c180_t4.target_fraction, 1.0)
        self.assertAlmostEqual(math.degrees(c180_t4.sample(6.0)[0]), 180.0, places=5)

        # FUEL-style: mid-flight tracks forward flight tangent (0 deg) rather than crabbing early
        # toward a perpendicular terminal viewpoint yaw (90 deg), then turns smoothly near the end.
        pos_fwd = StraightPosition(6.0, 0.0)
        c_fuel = build_yaw_trajectory(
            pos_fwd, [0.0, 0.0, 0.0], [{'point': pos_fwd.end[:2], 'yaw': math.pi / 2.0}],
            {'enabled': True, 'max_rate_rad_s': 1.2, 'max_acc_rad_s2': 2.0, 'segments': 10},
        )
        self.assertEqual(c_fuel.target_fraction, 1.0)
        self.assertLess(abs(math.degrees(c_fuel.sample(2.0)[0])), 20.0)
        self.assertAlmostEqual(math.degrees(c_fuel.sample(6.0)[0]), 90.0, places=5)

        # Opposing initial rate (+0.30 rad/s) when turning to -120 deg must turn negative, never positive.
        crev = build_yaw_trajectory(StraightPosition(2.5, math.radians(-120.0)), [0.0, 0.30, 0.0], [], YAW)
        self.assertLess(math.degrees(crev.sample(2.5)[0]), -8.0)
        self.assertLessEqual(crev.bounds()[0], 0.65 + 1e-7)
        self.assertLessEqual(crev.bounds()[1], 0.8 + 1e-7)

        # Harsh short-segment opposing rate+acc must succeed via free-terminal C2 fallback without YAW_INFEASIBLE.
        c_harsh = build_yaw_trajectory(StraightPosition(1.8, math.radians(-90.0)), [0.0, 0.58, 0.45], [], YAW)
        np.testing.assert_allclose(c_harsh.sample(0.0), [0.0, 0.58, 0.45], atol=1e-9)
        self.assertLessEqual(c_harsh.bounds()[0], 0.65 + 1e-7)
        self.assertLessEqual(c_harsh.bounds()[1], 0.8 + 1e-7)

        # Short-to-long handover near rate+acc limits must not suffer coarse control-polygon false infeasibility.
        c_long = build_yaw_trajectory(
            StraightPosition(6.0, math.radians(-90.0)), [0.0, 1.05, 1.5], [],
            {'enabled': True, 'max_rate_rad_s': 1.2, 'max_acc_rad_s2': 2.0},
        )
        np.testing.assert_allclose(c_long.sample(0.0), [0.0, 1.05, 1.5], atol=1e-9)
        self.assertLessEqual(c_long.bounds()[0], 1.2 + 1e-7)
        self.assertLessEqual(c_long.bounds()[1], 2.0 + 1e-7)
        sampled_rates = [abs(c_long.sample(t)[1]) for t in np.linspace(0.0, 6.0, 601)]
        self.assertLessEqual(max(sampled_rates), c_long.bounds()[0] + 1e-7)

    def test_yaw_aware_visit_ignores_frontiers_behind_camera(self):
        _, _, grid = _build_207_snapshot('pillar_room')
        p = np.array([-0.8, -0.4])
        # All frontiers in pillar_room are in front/side; facing directly opposite should record fewer or zero cells.
        u_all, _, _ = grid.policy.visible(grid, grid.cell(p), yaw=None)
        u_pos, _, _ = grid.policy.visible(grid, grid.cell(p), yaw=0.0)
        u_neg, _, _ = grid.policy.visible(grid, grid.cell(p), yaw=math.pi)
        self.assertTrue(u_pos.issubset(u_all))
        self.assertTrue(u_neg.issubset(u_all))
        self.assertTrue(len(u_pos & u_neg) == 0)
        for state in ([math.nan,0,0],[0,2,0],[0,0,2]):
            with self.assertRaises(ValueError):
                build_yaw_trajectory(StraightPosition(),state,[],YAW)


class TestCodexIntegration(unittest.TestCase):
    def test_worker_builds_start_curves_and_rehydrates_live_map(self):
        _, _, grid = _build_207_snapshot('pillar_room')
        grid.s['yaw_planner'] = dict(YAW)
        result = worker_plan_route({'grid':grid.to_worker_payload(), 'start':[-.8,-.4],
                                    'target':None, 'epoch':1, 'heading_hint':0.0,
                                    'motion':{'height':.4,'max_vel':.2,'max_acc':.25,'yaw_state':[0,0,0]}})
        self.assertTrue(result['route'])
        trajectory = hydrate_trajectory(result['traj_payload'], grid)
        self.assertIs(trajectory.grid, grid)
        self.assertIsNotNone(trajectory.yaw_trajectory)
        self.assertAlmostEqual(trajectory.yaw_trajectory.duration, trajectory.duration)
        restored = hydrate_trajectory(serialize_trajectory(trajectory), grid)
        np.testing.assert_allclose(restored.yaw_trajectory.sample(1), trajectory.yaw_trajectory.sample(1))

    def _handover(self, tracking_healthy=True, corrupt=False, process=False):
        cfg, _, grid = _make_room()
        planner_cfg = {**cfg['search']['sil_planner'], 'yaw_planner':dict(YAW),
                       'planning_mode':'preplan','continuous_handover':True,'no_directed_scan':True}
        planner = SilHandoverPlanner(planner_cfg, use_process_pool=process)
        try:
            if process:
                planner.warmup(timeout_s=20)
            old, _ = planner.build_start_trajectory(grid,[-1,0],[[0,0]],.4,.2,.25,start_yaw=.1)
            self.assertIsNotNone(old)
            planner.start_trajectory(old,100,[[.8,0]])
            elapsed = max(.45,old.duration-2.2)
            self.assertTrue(planner.maybe_submit_handover(100+elapsed,grid,old.sample(elapsed)[0],.1,.4,.2,.25))
            candidate = planner.pending_handover
            result = candidate['future'].result(timeout=20) if process else candidate['sync_result']
            self.assertEqual(result['status'],'OK')
            self.assertIsNotNone(result['traj_payload']['yaw_trajectory'])
            if corrupt:
                result['traj_payload']['yaw_trajectory']['control'][0] += .1
            commit = candidate['t_h_abs']+.01
            info = planner.try_commit_handover(commit,grid,old.sample(commit-100)[0],.1,.2,
                                               yaw_tracking_healthy=tracking_healthy)
            if tracking_healthy and not corrupt:
                self.assertIsNotNone(info, planner.handover_stats)
                self.assertLess(max(info['yaw_errors']),1e-7)
            else:
                self.assertIsNone(info)
                self.assertIs(planner.trajectory,old)
        finally:
            planner.shutdown()

    def test_handover_yaw_c2_across_spawn_process(self):
        self._handover(process=True)

    def test_handover_rejects_limited_or_discontinuous_yaw(self):
        self._handover(tracking_healthy=False)
        self._handover(corrupt=True)

    def test_isolated_runtime_contract(self):
        cfg = json.loads((ROOT/'配置.json').read_text(encoding='utf8'))
        self.assertEqual(cfg['commissioning']['expected_fcu_id'],7)
        self.assertEqual(cfg['runtime']['remote_relative'],'drone_ws/j200_search_exp2_codex')
        self.assertEqual(cfg['runtime']['web_port'],8175)
        self.assertTrue(cfg['search']['sil_planner']['yaw_planner']['enabled'])

    def test_feature_actions_are_ground_only_and_independent(self):
        tree = ast.parse((ROOT/'程序文件/sil_realflight_node.py').read_text(encoding='utf8'))
        navigator = next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='SilRealFlightNavigator')
        methods = [n for n in navigator.body if isinstance(n,ast.FunctionDef) and n.name in ('action','_require_ground_disarmed')]
        definition = ast.ClassDef(name='Harness',bases=[ast.Name(id='object',ctx=ast.Load())],keywords=[],body=methods,decorator_list=[])
        scope = {'np':np,'time':time,'json':json}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[definition],type_ignores=[])),'feature_action','exec'),scope)
        node = scope['Harness']()
        node.state = SimpleNamespace(armed=False,connected=True)
        node.phase = 'READY'
        node.times = {'fcu':10.0}
        node.now = lambda: 10.0
        node.sil_cfg = {'local_view_refinement':{'enabled':True},'yaw_planner':dict(YAW)}
        node.sil_planner = SimpleNamespace(cfg=copy.deepcopy(node.sil_cfg),clear_motion=mock.Mock())
        node._rebuild_sil_grid = mock.Mock()
        node.event = mock.Mock()
        message = {'action':'set_codex_options','local_view_refinement':False,'yaw_planner':True}
        node.action(message)
        self.assertFalse(node.sil_planner.cfg['local_view_refinement']['enabled'])
        self.assertTrue(node.sil_planner.cfg['yaw_planner']['enabled'])
        node.state.armed = True
        with self.assertRaises(ValueError): node.action(message)
        self.assertEqual(node._rebuild_sil_grid.call_count,1)

    def test_search_display_writer_accepts_current_grid_contract(self):
        from search_io import SearchIO
        _, grid, _ = _build_207_snapshot('pillar_room')
        with tempfile.TemporaryDirectory() as directory:
            writer = SearchIO(Path(directory))
            try:
                writer.submit({'bounds_m':[-2,-2,2,2], 'grid':{'rows':grid.rows,
                               'origin':grid.origin.tolist(),'resolution':grid.r},'active':False},
                              grid,[],0,set(),0)
                deadline = time.monotonic()+2.0
                while writer.body == b'{}' and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertIsNone(writer.error)
                self.assertIn('ground_search',json.loads(writer.body))
            finally:
                writer.close()

    def test_http_assets_with_versions_and_search_snapshot(self):
        tree = ast.parse((ROOT/'程序文件/sil_realflight_node.py').read_text(encoding='utf8'))
        method = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='http_resource')
        scope = {'ROOT':ROOT,'time':time,'json':json}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'http_resource','exec'),scope)
        node = SimpleNamespace(search_io=SimpleNamespace(body=b'{"active":false}'),
                               snapshot={'generation':'test'},generation='test',last_ground=0.0)
        resource = scope['http_resource']
        body, mime = resource(node,'/web_overlay.js?v=test')
        self.assertIn(b'set_codex_options',body)
        self.assertIn('javascript',mime)
        self.assertEqual(resource(node,'/api/search')[0],node.search_io.body)
        self.assertEqual(json.loads(resource(node,'/api/state?view=web')[0])['generation'],'test')
        self.assertGreater(node.last_ground,0.0)
        self.assertIsNone(resource(node,'/../配置.json'))

    def test_live_output_samples_yaw_and_has_no_inline_start_solver(self):
        tree = ast.parse((ROOT/'程序文件/sil_realflight_node.py').read_text(encoding='utf8'))
        navigator = next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='SilRealFlightNavigator')
        methods = {n.name:n for n in navigator.body if isinstance(n,ast.FunctionDef)}
        self.assertIn('http_resource',methods)
        self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr=='build_start_trajectory' for n in ast.walk(methods['search_tick'])))
        self.assertTrue(any(isinstance(n,ast.Name) and n.id=='trajectory_yaw_reference' for n in ast.walk(methods['output'])))


if __name__ == '__main__':
    unittest.main()
