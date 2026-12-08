"""HITL adapter checks without importing ROS or sending flight commands."""
import ast
import copy
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'程序文件'), str(ROOT.parent/'3.实飞测试/程序文件')]
from test_replay_207_maps import _build_207_snapshot


def harness_methods(*names, **scope):
    tree = ast.parse((ROOT/'测试/nx_hitl/nx_hitl_explorer_node.py').read_text(encoding='utf8'))
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NxHitlExplorerNode')
    methods = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    definition = ast.ClassDef(name='Harness',bases=[],keywords=[],body=methods,decorator_list=[])
    namespace = {'np':np, **scope}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[definition],type_ignores=[])),'hitl-adapter','exec'),namespace)
    return namespace['Harness']()


class TestHitlCodex(unittest.TestCase):
    def test_idle_request_builds_both_curves_in_worker(self):
        _, obs, grid = _build_207_snapshot('pillar_room')
        node = harness_methods('_submit_idle_route')
        node.obs_grid = obs
        node.sil_grid = grid
        node.planner = SimpleNamespace(worker_busy=lambda:False, submit_route_plan=mock.Mock(return_value=True))
        node.pure_exploration = True
        node.target_found = False
        node.height = .8
        node.max_vel = .2
        node.max_acc = .25
        node.yaw_ref = .3
        self.assertTrue(node._submit_idle_route(np.array([-.8,-.4,.8]), .3))
        payload = node.planner.submit_route_plan.call_args.kwargs
        self.assertEqual(payload['motion']['yaw_state'], [.3,0,0])
        self.assertEqual(payload['motion']['max_vel'], .2)

    def test_feature_switch_rejected_while_armed(self):
        node = harness_methods('_web_cmd')
        node.lock = threading.RLock()
        node.mav_armed = True
        node.phase = 'HOVER'
        message = {'action':'set_codex_options','local_view_refinement':True,'yaw_planner':False}
        self.assertFalse(node._web_cmd(message)['ok'])
        node.mav_armed = False
        node.phase = 'IDLE'
        node.sil_cfg = {'local_view_refinement':{'enabled':True},'yaw_planner':{'enabled':True}}
        node.sil_grid = SimpleNamespace(s=copy.deepcopy(node.sil_cfg))
        node.planner = SimpleNamespace(cfg=copy.deepcopy(node.sil_cfg),clear_motion=mock.Mock())
        node._log_event = mock.Mock()
        self.assertTrue(node._web_cmd(message)['ok'])
        self.assertFalse(node.sil_grid.s['yaw_planner']['enabled'])
        self.assertFalse(node.planner.cfg['yaw_planner']['enabled'])

    def test_setpoint_sends_yaw_rate_feedforward_and_preserves_position(self):
        class PositionTarget:
            FRAME_LOCAL_NED = 1
            IGNORE_YAW_RATE = 2048
            def __init__(self):
                self.header = SimpleNamespace()
                self.position = SimpleNamespace()
                self.velocity = SimpleNamespace()
                self.acceleration_or_force = SimpleNamespace()
        node = harness_methods('_send_setpoint',PositionTarget=PositionTarget)
        node.get_clock = lambda:SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:None))
        node.z0 = .2
        node.sp_pub = SimpleNamespace(publish=mock.Mock())
        node.jitter = SimpleNamespace(mark=mock.Mock())
        node._send_setpoint([1,2,.8], [0,0,0], [0,0,0], .5, .3)
        message = node.sp_pub.publish.call_args.args[0]
        self.assertEqual(message.type_mask, 0)
        self.assertAlmostEqual(message.position.z, 1.0)
        self.assertEqual(message.yaw, .5)
        self.assertAlmostEqual(message.yaw_rate, .3)

    def test_control_uses_yaw_sampler_and_live_guard(self):
        tree = ast.parse((ROOT/'测试/nx_hitl/nx_hitl_explorer_node.py').read_text(encoding='utf8'))
        method = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_control_tick')
        self.assertTrue(any(isinstance(n,ast.Name) and n.id=='trajectory_yaw_reference' for n in ast.walk(method)))
        self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr=='build_start_trajectory' for n in ast.walk(method)))
        calls = [n for n in ast.walk(method) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='try_commit_handover']
        self.assertTrue(any(k.arg=='yaw_tracking_healthy' for k in calls[0].keywords))


if __name__ == '__main__':
    unittest.main()
