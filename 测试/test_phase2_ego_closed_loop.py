"""Phase 2 Docker SIL verification: LIVE C++ EGO 3D mapping + SIL C2 continuous handover.

Tests four end-to-end contracts against j200-ego-sil:humble-v1 without touching
1.软件在环/ or 3.实飞测试/:
  1. Production ego_launch.py spawns 1 map-only ego_planner_node (use_sim_time=False)
     and 0 traj_server nodes; sil_realflight_node._build_ros_navigator_class() imports
     cleanly under ROS 2 Humble.
  2. Real C++ EGO 3D raycast/probabilistic mapping exports /nav/navigation_view &
     /nav/map_ready; ObservedGrid + RealFlightSilGrid obey Fix-1/Fix-4 exact safe_mask
     parity and enforce revision reload (p2_revA -> p2_revB).
  3. End-to-end 50 Hz closed-loop exploration in a 4m x 4m 2-pillar room across all three
     .207 speed tiers ((0.20, 0.25), (0.35, 0.40), (0.50, 0.55)): >= 1 C2 handover
     committed with dp < 1e-5, dv < 1e-5, da < 1e-4, planner.trajectory.grid is sil_grid,
     0 collisions, 0 bounds violations, 0 false Defense-2 corridor trips, 0 EGO bsplines.
  4. Map-only ego_planner_node CPU sanity (< 80% single-core CPU without traj_server, Fix-5).
"""
import array
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

_TEST_DIR = Path(__file__).resolve().parent
_PKG_ROOT = _TEST_DIR.parent
_EXP2 = _PKG_ROOT.parent
_EXP2_RF = _EXP2 / '3.实飞测试'
_EXP2_SIL = _EXP2 / '1.软件在环'
_EXP1_RF = _EXP2.parent / '实验一视觉下单机自主避障导航/3.实飞测试'

for _p in (_EXP1_RF / '程序文件', _EXP2_RF / '程序文件', _PKG_ROOT / '程序文件'):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))


def _load_sil_sim_core():
    spec = importlib.util.spec_from_file_location('sil_sim_core_phase2', _EXP2_SIL / '程序文件/core/core.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sil_sim_core = _load_sil_sim_core()


def _make_depth_camera():
    return {
        'width': 320,
        'height': 240,
        'fps': 10,
        'hfov_deg': 87.0,
        'vfov_deg': 58.0,
        'near': 0.25,
        'far': 5.0,
        'noise_std_m': 0.002,
        'dropout_fraction': 0.001,
        'body_offset_flu': [0.08, 0.0, 0.0],
        'render_stride': 2,
    }


def _extract_launch_nodes(ld):
    from launch_ros.actions import Node as LaunchNode
    out = []
    for entity in ld.entities:
        if isinstance(entity, LaunchNode):
            out.append(entity)
    return out


def _sub_text(val):
    if isinstance(val, (list, tuple)):
        return ''.join(str(_sub_text(x)) for x in val)
    return getattr(val, 'text', val)


def _node_executable(node_action):
    for attr in ('node_executable', '_Node__node_executable'):
        val = getattr(node_action, attr, None)
        if val is not None:
            return str(_sub_text(val))
    return repr(node_action)


def _node_params(node_action):
    raw = getattr(node_action, '_Node__parameters', None) or ()
    merged = {}
    for item in raw:
        if isinstance(item, dict):
            for k, v in item.items():
                merged[str(_sub_text(k))] = _sub_text(v)
    return merged


def _node_remappings(node_action):
    raw = getattr(node_action, '_Node__remappings', None) or ()
    pairs = []
    for src, dst in raw:
        pairs.append((str(_sub_text(src)), str(_sub_text(dst))))
    return pairs


def _find_proc_pids(substr):
    pids = []
    needle = substr.encode('utf-8')
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            cmd = Path(f'/proc/{name}/cmdline').read_bytes()
        except OSError:
            continue
        if needle in cmd:
            pids.append(int(name))
    return pids


def _proc_cpu_seconds(pid):
    stat_txt = Path(f'/proc/{pid}/stat').read_text(encoding='utf-8')
    rparen = stat_txt.rfind(')')
    fields = stat_txt[rparen + 2:].split()
    utime = int(fields[11])
    stime = int(fields[12])
    clk_tck = os.sysconf(os.sysconf_names['SC_CLK_TCK'])
    return (utime + stime) / float(clk_tck)


def _project_obs_safe(obs_grid, sil_grid, body=0.20):
    """Project ObservedGrid.safe_mask(body) onto sil_grid's [ix, iy] frame."""
    ox, oy = float(obs_grid.origin[0]), float(obs_grid.origin[1])
    wx = sil_grid.lo[0] + (np.arange(sil_grid.n[0], dtype=float) + 0.5) * sil_grid.res
    wy = sil_grid.lo[1] + (np.arange(sil_grid.n[1], dtype=float) + 0.5) * sil_grid.res
    col_x = np.floor((wx - ox) / float(obs_grid.r) + 1e-8).astype(int)
    row_y = np.floor((wy - oy) / float(obs_grid.r) + 1e-8).astype(int)
    vx = (col_x >= 0) & (col_x < obs_grid.w)
    vy = (row_y >= 0) & (row_y < obs_grid.h)
    out = np.zeros(tuple(sil_grid.n), dtype=bool)
    if np.any(vx) and np.any(vy):
        sm = obs_grid.safe_mask(body)
        out[np.ix_(np.nonzero(vx)[0], np.nonzero(vy)[0])] = sm[np.ix_(row_y[vy], col_x[vx])].T
    return out


class EgoProcessRunner:
    """Manages an isolated ros2 launch phase2_ego_sil_launch.py process group."""

    def __init__(self, env_overrides):
        self.env = os.environ.copy()
        self.env.update({k: str(v) for k, v in env_overrides.items()})
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            ['ros2', 'launch', str(_TEST_DIR / 'phase2_ego_sil_launch.py')],
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.proc is None:
            return
        try:
            pgid = os.getpgid(self.proc.pid)
        except ProcessLookupError:
            return
        for sig, timeout in ((signal.SIGINT, 4.0), (signal.SIGTERM, 2.0), (signal.SIGKILL, 2.0)):
            if self.proc.poll() is not None:
                break
            try:
                os.killpg(pgid, sig)
                self.proc.wait(timeout=timeout)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue


def _build_ros_driver_class():
    from builtin_interfaces.msg import Time as RosTime
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image
    from std_msgs.msg import Empty, String

    class EgoTestDriver(Node):
        def __init__(self, name):
            super().__init__(name)
            self.clock_pub = self.create_publisher(Clock, '/clock', 10)
            self.odom_pub = self.create_publisher(Odometry, '/nav/odom', 10)
            self.pose_pub = self.create_publisher(PoseStamped, '/nav/camera_pose', 10)
            self.depth_pub = self.create_publisher(Image, '/nav/depth', 10)

            self.view_msgs = []
            self.latest_view = None
            self.latest_view_wall = 0.0
            self.map_ready_count = 0
            self.ego_bspline_count = 0
            self._bspline_subscribed = False

            self.create_subscription(
                String,
                '/nav/navigation_view',
                self._on_view,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
            )
            self.create_subscription(Empty, '/nav/map_ready', self._on_ready, 10)

        def _subscribe_unused_bspline(self):
            if self._bspline_subscribed:
                return
            try:
                from rosidl_runtime_py.utilities import get_message
                for topic_name in ('/nav/unused_ego_bspline', '/nav/bspline'):
                    for name, types in self.get_topic_names_and_types():
                        if name == topic_name and types:
                            msg_cls = get_message(types[0])
                            self.create_subscription(msg_cls, topic_name, self._on_bspline, 10)
                            self._bspline_subscribed = True
                            return
            except Exception:
                pass

        def _on_bspline(self, _msg):
            self.ego_bspline_count += 1

        def _on_view(self, msg):
            try:
                data = json.loads(msg.data)
            except ValueError:
                return
            self.latest_view = data
            self.latest_view_wall = time.monotonic()
            self.view_msgs.append(data)

        def _on_ready(self, _msg):
            self.map_ready_count += 1

        @staticmethod
        def _ros_time(sim_t):
            ns = int(round(float(sim_t) * 1e9))
            return RosTime(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)

        def publish_clock_and_odom(self, sim_t, pos, vel, R_body):
            stamp = self._ros_time(sim_t)
            self.clock_pub.publish(Clock(clock=stamp))

            od = Odometry()
            od.header.stamp = stamp
            od.header.frame_id = 'world'
            od.child_frame_id = 'body_flu'
            od.pose.pose.position.x = float(pos[0])
            od.pose.pose.position.y = float(pos[1])
            od.pose.pose.position.z = float(pos[2])
            qx, qy, qz, qw = map(float, sil_sim_core.quaternion(R_body))
            od.pose.pose.orientation.x = qx
            od.pose.pose.orientation.y = qy
            od.pose.pose.orientation.z = qz
            od.pose.pose.orientation.w = qw
            od.twist.twist.linear.x = float(vel[0])
            od.twist.twist.linear.y = float(vel[1])
            od.twist.twist.linear.z = float(vel[2])
            self.odom_pub.publish(od)

        def publish_depth_and_pose(self, sim_t, depth_u16, origin, cam_R, width, height):
            stamp = self._ros_time(sim_t)
            im = Image()
            im.header.stamp = stamp
            im.header.frame_id = 'camera_depth_optical_frame'
            im.width = int(width)
            im.height = int(height)
            im.encoding = '16UC1'
            im.is_bigendian = 0
            im.step = int(width) * 2
            im.data = array.array('B', np.asarray(depth_u16, dtype='<u2').tobytes())

            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = 'world'
            ps.pose.position.x = float(origin[0])
            ps.pose.position.y = float(origin[1])
            ps.pose.position.z = float(origin[2])
            qx, qy, qz, qw = map(float, sil_sim_core.quaternion(cam_R))
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw

            self.pose_pub.publish(ps)
            self.depth_pub.publish(im)

    return EgoTestDriver


def _wait_for_ego_subscriptions(driver, runner, sim_t, timeout_s=15.0):
    import rclpy
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if runner.proc.poll() is not None:
            raise RuntimeError(f'ego_planner_node exited prematurely with code {runner.proc.returncode}')
        driver.clock_pub.publish(driver._ros_time_msg if hasattr(driver, '_ros_time_msg') else _clock_msg(driver, sim_t))
        rclpy.spin_once(driver, timeout_sec=0.05)
        if (driver.odom_pub.get_subscription_count() >= 1
                and driver.depth_pub.get_subscription_count() >= 1
                and driver.pose_pub.get_subscription_count() >= 1):
            driver._subscribe_unused_bspline()
            return
    raise TimeoutError('Timed out waiting for ego_planner_node subscriptions')


def _clock_msg(driver, sim_t):
    from rosgraph_msgs.msg import Clock
    return Clock(clock=driver._ros_time(sim_t))


class TestPhase2EgoClosedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import rclpy
        cls._rclpy = rclpy
        rclpy.init()
        cls.Driver = _build_ros_driver_class()
        cls.cfg = json.loads((_PKG_ROOT / '配置.json').read_text(encoding='utf-8'))

    @classmethod
    def tearDownClass(cls):
        if cls._rclpy.ok():
            cls._rclpy.shutdown()

    def test_01_production_ego_launch_and_ros2_imports(self):
        import core
        import ego_launch
        import sil_realflight_node

        tmp_dir = tempfile.mkdtemp(prefix='phase2_t01_')
        orig_shared_root = core._shared.ROOT
        orig_root = core.ROOT
        try:
            tmp_path = Path(tmp_dir)
            shutil.copy2(_PKG_ROOT / '配置.json', tmp_path / '配置.json')
            rec_dir = tmp_path / '运行记录'
            rec_dir.mkdir(parents=True, exist_ok=True)
            (rec_dir / 'camera_intrinsics.json').write_text(
                json.dumps({
                    'width': 640,
                    'height': 480,
                    'fx': 385.0,
                    'fy': 385.0,
                    'cx': 320.0,
                    'cy': 240.0,
                    'frame': 'camera_depth_optical_frame',
                }),
                encoding='utf-8',
            )
            core._shared.ROOT = tmp_path
            core.ROOT = tmp_path
            with mock.patch.object(ego_launch, 'runtime_environment', return_value={}):
                ld = ego_launch.generate_launch_description()

            nodes = _extract_launch_nodes(ld)
            exes = [_node_executable(n) for n in nodes]
            ego_nodes = [n for n, e in zip(nodes, exes) if 'ego_planner_node' in e]
            traj_nodes = [n for n, e in zip(nodes, exes) if 'traj_server' in e]
            self.assertEqual(len(ego_nodes), 1, f'Expected 1 ego_planner_node, got {exes}')
            self.assertEqual(len(traj_nodes), 0, f'Expected 0 traj_server nodes, got {exes}')

            params = _node_params(ego_nodes[0])
            self.assertFalse(params['use_sim_time'])
            self.assertTrue(params['nav/search_export'])
            remaps = dict(_node_remappings(ego_nodes[0]))
            self.assertEqual(remaps.get('planning/bspline'), '/nav/unused_ego_bspline')
        finally:
            core._shared.ROOT = orig_shared_root
            core.ROOT = orig_root
            shutil.rmtree(tmp_dir, ignore_errors=True)

        nav_cls = sil_realflight_node._build_ros_navigator_class()
        self.assertTrue(hasattr(nav_cls, 'output'))
        self.assertTrue(hasattr(nav_cls, 'search_tick'))
        self.assertIn('set_sil_planner', nav_cls.allowed_actions)
        self.assertIn('set_pure_exploration', nav_cls.allowed_actions)

    def test_02_ego_3d_probabilistic_mapping_and_revision_reload(self):
        from field_grid import ObservedGrid
        from sil_grid_adapter import RealFlightSilGrid

        cam = _make_depth_camera()
        fx, fy, cx, cy = sil_sim_core.intrinsics(cam)
        renderer = sil_sim_core.DepthRenderer(cam, seed=201)
        boxes = [{'id': 'pillar_front', 'center': [1.20, 0.0, 1.0], 'size': [0.40, 0.60, 2.0]}]
        room_min = [-2.2, -2.2, 0.0]
        room_max = [2.2, 2.2, 2.5]

        def run_single_revision(rev, height, inflation, driver_name):
            env = {
                'PHASE2_HEIGHT': height,
                'PHASE2_MAX_VEL': 0.25,
                'PHASE2_MAX_ACC': 0.30,
                'PHASE2_INFLATION': inflation,
                'PHASE2_FENCE': 3.0,
                'PHASE2_REVISION': rev,
                'PHASE2_USE_SIM_TIME': 'true',
                'PHASE2_CAM_WIDTH': cam['width'],
                'PHASE2_CAM_HEIGHT': cam['height'],
                'PHASE2_FX': fx,
                'PHASE2_FY': fy,
                'PHASE2_CX': cx,
                'PHASE2_CY': cy,
                'PHASE2_CAM_NEAR': cam['near'],
                'PHASE2_CAM_FAR': cam['far'],
                'PHASE2_SKIP_PIXEL': 2,
            }
            driver = self.Driver(driver_name)
            try:
                with EgoProcessRunner(env) as runner:
                    sim_ms = 100_000
                    sim_t = sim_ms / 1000.0
                    _wait_for_ego_subscriptions(driver, runner, sim_t, timeout_s=15.0)
                    p = np.array([0.0, 0.0, height], dtype=float)
                    R = sil_sim_core.rpy_matrix(0.0, 0.0, 0.0)
                    deadline = time.monotonic() + 15.0
                    view_ok = None
                    for step in range(80):
                        sim_ms = 100_000 + (step + 1) * 50
                        sim_t = sim_ms / 1000.0
                        driver.publish_clock_and_odom(sim_t, p, np.zeros(3), R)
                        if step % 2 == 0:
                            depth_u16, origin, cam_R = renderer.render(p, R, boxes, room_min, room_max)
                            driver.publish_depth_and_pose(sim_t, depth_u16, origin, cam_R, cam['width'], cam['height'])
                        self._rclpy.spin_once(driver, timeout_sec=0.03)
                        if driver.latest_view is not None and driver.map_ready_count >= 1:
                            sg = driver.latest_view.get('search_grid', {})
                            if any('#' in row for row in sg.get('rows', [])) and any('.' in row for row in sg.get('rows', [])):
                                view_ok = (driver.latest_view, sim_t)
                                if step >= 20:
                                    break
                        if time.monotonic() > deadline:
                            break
                    self.assertIsNotNone(view_ok, f'EGO failed to export obstacle+free view for {rev}')
                    self.assertGreaterEqual(driver.map_ready_count, 1)
                    self.assertEqual(driver.ego_bspline_count, 0)
                    return view_ok
            finally:
                driver.destroy_node()

        view_a, sim_ta = run_single_revision('p2_revA', 0.40, 0.15, 'phase2_t02_revA')
        sg_a = view_a['search_grid']
        rev_a_val = sg_a.get('revision', view_a.get('revision'))
        self.assertEqual(rev_a_val, 'p2_revA')

        # Mismatched revision MUST be rejected by ObservedGrid when EGO stamps revision
        with self.assertRaises(ValueError):
            ObservedGrid(view_a, 'p2_revB', 0.40, 0.15, sim_ta)

        obs_a = ObservedGrid(view_a, 'p2_revA', 0.40, 0.15, sim_ta)
        sil_cfg = dict(self.cfg['search']['sil_planner'])
        grid_settings = {
            **sil_cfg,
            'resolution': 0.05,
            'bounds_m': [-2.0, -2.0, 2.0, 2.0],
            'pure_exploration_mode': True,
        }
        sil_a = RealFlightSilGrid(grid_settings, height=0.40, body_radius=0.20)
        self.assertTrue(sil_a.sync_from_observed_grid(obs_a))
        self.assertFalse(obs_a.safe([1.20, 0.0]))
        self.assertFalse(bool(sil_a.safe()[sil_a.cell([1.20, 0.0])]))
        self.assertTrue(bool(sil_a.safe()[sil_a.cell([0.55, 0.0])]))
        expected_safe_a = _project_obs_safe(obs_a, sil_a, 0.20) & sil_a.inside_bounds_mask
        self.assertTrue(np.array_equal(sil_a.safe(), expected_safe_a))

        view_b, sim_tb = run_single_revision('p2_revB', 0.60, 0.25, 'phase2_t02_revB')
        sg_b = view_b['search_grid']
        self.assertEqual(sg_b.get('revision', view_b.get('revision')), 'p2_revB')
        self.assertAlmostEqual(float(view_b['height']), 0.60, places=3)
        self.assertAlmostEqual(float(view_b['inflation']), 0.25, places=3)
        with self.assertRaises(ValueError):
            ObservedGrid(view_b, 'p2_revA', 0.60, 0.25, sim_tb)
        obs_b = ObservedGrid(view_b, 'p2_revB', 0.60, 0.25, sim_tb)
        sil_b = RealFlightSilGrid(grid_settings, height=0.60, body_radius=0.20)
        self.assertTrue(sil_b.sync_from_observed_grid(obs_b))
        self.assertTrue(np.array_equal(sil_b.safe(), _project_obs_safe(obs_b, sil_b, 0.20) & sil_b.inside_bounds_mask))

        print(
            f"PHASE2_TEST02_OK revA=({float(view_a['height']):.2f},{float(view_a['inflation']):.2f}) "
            f"revB=({float(view_b['height']):.2f},{float(view_b['inflation']):.2f}) safe_parity=exact",
            flush=True,
        )

    def test_03_closed_loop_4x4_three_speed_tiers_continuous_handover(self):
        from field_grid import ObservedGrid
        from search_heading import heading_reference
        from sil_grid_adapter import RealFlightSilGrid
        from sil_handover_planner import SilHandoverPlanner
        from sil_realflight_node import bspline_cruise_corridor_safe

        cam = _make_depth_camera()
        fx, fy, cx, cy = sil_sim_core.intrinsics(cam)
        bounds = [-2.0, -2.0, 2.0, 2.0]
        fence = 3.0
        height = 0.40
        inflation = 0.25
        body_radius = 0.20
        room_min = [-2.2, -2.2, 0.0]
        room_max = [2.2, 2.2, 2.5]
        boxes = [
            {'id': 'pillar_a', 'center': [-0.35, 0.45, 1.0], 'size': [0.30, 0.36, 2.0]},
            {'id': 'pillar_b', 'center': [0.75, -0.45, 1.0], 'size': [0.30, 0.36, 2.0]},
        ]
        tiers = [
            ('tier1_low', 0.20, 0.25, 32.0),
            ('tier2_mid', 0.35, 0.40, 24.0),
            ('tier3_fast', 0.50, 0.55, 22.0),
        ]

        tier_summaries = []
        for tier_idx, (tier_name, max_vel, max_acc, max_sim_s) in enumerate(tiers):
            with self.subTest(tier=tier_name):
                rev = f'p2_{tier_name}'
                env = {
                    'PHASE2_HEIGHT': height,
                    'PHASE2_MAX_VEL': max_vel,
                    'PHASE2_MAX_ACC': max_acc,
                    'PHASE2_INFLATION': inflation,
                    'PHASE2_FENCE': fence,
                    'PHASE2_REVISION': rev,
                    'PHASE2_USE_SIM_TIME': 'true',
                    'PHASE2_CAM_WIDTH': cam['width'],
                    'PHASE2_CAM_HEIGHT': cam['height'],
                    'PHASE2_FX': fx,
                    'PHASE2_FY': fy,
                    'PHASE2_CX': cx,
                    'PHASE2_CY': cy,
                    'PHASE2_CAM_NEAR': cam['near'],
                    'PHASE2_CAM_FAR': cam['far'],
                    'PHASE2_SKIP_PIXEL': 2,
                }
                sil_cfg = dict(self.cfg['search']['sil_planner'])
                sil_cfg.update({
                    'planning_mode': 'preplan',
                    'trajectory_type': 'bspline',
                    'continuous_handover': True,
                    'look_while_flying': True,
                    'no_directed_scan': False,
                    'resolution': 0.05,
                    'bounds_m': list(bounds),
                    'pure_exploration_mode': True,
                })
                planner = SilHandoverPlanner(sil_cfg, use_process_pool=True)
                self.assertTrue(planner.warmup(timeout_s=15.0))
                sil_grid = RealFlightSilGrid(sil_cfg, height=height, body_radius=body_radius)
                renderer = sil_sim_core.DepthRenderer(cam, seed=210 + tier_idx)
                driver = self.Driver(f'phase2_t03_{tier_name}')

                handovers = []
                max_dp = 0.0
                max_dv = 0.0
                max_da = 0.0
                min_clr = float('inf')
                false_corridor_trips = 0
                genuine_map_replans = 0
                valid_views = 0
                stale_view_drops = 0
                last_view_err = None
                wall_started = time.monotonic()

                try:
                    with EgoProcessRunner(env) as runner:
                        sim_ms = (200 + tier_idx * 100) * 1000
                        sim_t = sim_ms / 1000.0
                        _wait_for_ego_subscriptions(driver, runner, sim_t, timeout_s=15.0)

                        p = np.array([-1.25, -1.25, height], dtype=float)
                        v = np.zeros(3, dtype=float)
                        yaw = -2.35
                        yaw_ref = yaw

                        def _sync_grid_from_view(now_s):
                            if driver.latest_view is None:
                                return None, False
                            try:
                                obs = ObservedGrid(driver.latest_view, rev, height, inflation, now_s)
                            except ValueError:
                                return None, False
                            prev_ver = sil_grid.version
                            changed = sil_grid.sync_from_observed_grid(obs)
                            return obs, (changed or obs_grid is None)

                        obs_grid = None
                        # Warmup scan across SW corner at 1.0x real-time so behind p0 clears cleanly
                        warmup_yaws = [-2.35, -2.85, -1.65, -0.80, 0.0]
                        for wy in warmup_yaws:
                            for sub in range(6):
                                t_wu = time.monotonic()
                                sim_ms += 50
                                sim_t = sim_ms / 1000.0
                                yaw = wy
                                yaw_ref = wy
                                R = sil_sim_core.rpy_matrix(0.0, 0.0, yaw)
                                driver.publish_clock_and_odom(sim_t, p, np.zeros(3), R)
                                if sub % 2 == 0:
                                    depth_u16, origin, cam_R = renderer.render(p, R, boxes, room_min, room_max)
                                    driver.publish_depth_and_pose(sim_t, depth_u16, origin, cam_R, cam['width'], cam['height'])
                                self._rclpy.spin_once(driver, timeout_sec=0.02)
                                for _ in range(5):
                                    self._rclpy.spin_once(driver, timeout_sec=0.0)
                                rem_wu = 0.05 - (time.monotonic() - t_wu)
                                if rem_wu > 0.001:
                                    time.sleep(rem_wu)

                        # Extra 1.0x settle spins until initial obs_grid & safe region are populated
                        for _ in range(40):
                            t_st = time.monotonic()
                            sim_ms += 50
                            sim_t = sim_ms / 1000.0
                            R = sil_sim_core.rpy_matrix(0.0, 0.0, yaw)
                            driver.publish_clock_and_odom(sim_t, p, np.zeros(3), R)
                            depth_u16, origin, cam_R = renderer.render(p, R, boxes, room_min, room_max)
                            driver.publish_depth_and_pose(sim_t, depth_u16, origin, cam_R, cam['width'], cam['height'])
                            self._rclpy.spin_once(driver, timeout_sec=0.02)
                            for _ in range(5):
                                self._rclpy.spin_once(driver, timeout_sec=0.0)
                            if driver.latest_view is not None and driver.map_ready_count >= 1:
                                cand_obs, _ = _sync_grid_from_view(sim_t)
                                if cand_obs is not None:
                                    obs_grid = cand_obs
                                    c0 = sil_grid.cell(p[:2])
                                    if (int(sil_grid.safe().sum()) >= 30
                                            and sil_grid.inside(c0)
                                            and (sil_grid.safe()[c0] or sil_grid.nearest_safe(p[:2], 0.15, obs_grid=obs_grid) is not None)):
                                        rem_st = 0.05 - (time.monotonic() - t_st)
                                        if rem_st > 0.001:
                                            time.sleep(rem_st)
                                        break
                            rem_st = 0.05 - (time.monotonic() - t_st)
                            if rem_st > 0.001:
                                time.sleep(rem_st)

                        self.assertIsNotNone(obs_grid, f'{tier_name}: initial EGO ObservedGrid missing')
                        c0 = sil_grid.cell(p[:2])
                        if not (sil_grid.inside(c0) and sil_grid.safe()[c0]):
                            esc0 = sil_grid.nearest_safe(p[:2], max_dist=0.15, obs_grid=obs_grid)
                            self.assertIsNotNone(esc0, f'{tier_name}: start cell not safe after SW corner scan')
                            p[:2] = esc0

                        sim_start = sim_t
                        dt = 0.02
                        next_search_t = sim_t
                        traj_validated_safe_mask = None
                        braking = False
                        last_view_seen = driver.latest_view

                        total_steps = int(round(max_sim_s / dt))
                        for step in range(total_steps):
                            tick_wall0 = time.monotonic()
                            sim_ms += 20
                            sim_t = sim_ms / 1000.0
                            R = sil_sim_core.rpy_matrix(0.0, 0.0, yaw)
                            driver.publish_clock_and_odom(sim_t, p, v, R)
                            if step % 5 == 0:
                                depth_u16, origin, cam_R = renderer.render(p, R, boxes, room_min, room_max)
                                driver.publish_depth_and_pose(sim_t, depth_u16, origin, cam_R, cam['width'], cam['height'])

                            # Pace closed loop at ~1.0x real-time so EGO's 2 Hz wall timer stays fresh (< 1.0 s)
                            target_wall = 0.020
                            self._rclpy.spin_once(driver, timeout_sec=0.008)
                            for _ in range(5):
                                self._rclpy.spin_once(driver, timeout_sec=0.0)
                            rem_wall = target_wall - (time.monotonic() - tick_wall0)
                            if rem_wall > 0.001:
                                time.sleep(rem_wall)
                            for _ in range(5):
                                self._rclpy.spin_once(driver, timeout_sec=0.0)

                            if driver.latest_view is not None and driver.latest_view is not last_view_seen:
                                last_view_seen = driver.latest_view
                                try:
                                    cand_obs = ObservedGrid(driver.latest_view, rev, height, inflation, sim_t)
                                except ValueError as exc:
                                    cand_obs = None
                                    stale_view_drops += 1
                                    view_stamp = float(driver.latest_view.get('search_grid', {}).get('stamp', 0.0))
                                    last_view_err = f'{exc} (dt={sim_t - view_stamp:+.6e})'
                                if cand_obs is not None:
                                    obs_grid = cand_obs
                                    sil_grid.sync_from_observed_grid(obs_grid)
                                    valid_views += 1

                            # 50 Hz atomic handover commit check
                            if planner.trajectory is not None and not braking:
                                # Ensure worker approaching t_h_abs gets a tiny wall slice instead of fake lateness
                                cand_pending = planner.pending_handover
                                if cand_pending is not None and sim_t >= float(cand_pending['t_h_abs']) - dt:
                                    fut = cand_pending.get('future')
                                    wait_dl = time.monotonic() + 0.05
                                    while fut is not None and not fut.done() and time.monotonic() < wait_dl:
                                        time.sleep(0.002)

                                committed = planner.try_commit_handover(
                                    sim_t, sil_grid, p, yaw, max_vel,
                                    inputs_healthy=True,
                                )
                                if committed is not None:
                                    handovers.append(committed)
                                    self.assertIs(planner.trajectory.grid, sil_grid)
                                    self.assertLess(committed['dp'], 1e-5)
                                    self.assertLess(committed['dv'], 1e-5)
                                    self.assertLess(committed['da'], 1e-4)
                                    max_dp = max(max_dp, float(committed['dp']))
                                    max_dv = max(max_dv, float(committed['dv']))
                                    max_da = max(max_da, float(committed['da']))
                                    traj_validated_safe_mask = sil_grid.safe().copy()

                            # 5 Hz search tick (route planning + handover submission)
                            if sim_t >= next_search_t - 1e-9:
                                next_search_t = sim_t + 0.20
                                if not braking:
                                    polled = planner.poll_route_plan()
                                    if polled is not None and planner.trajectory is None:
                                        res, _ = polled
                                        route = res.get('route') or []
                                        if route:
                                            traj, tail = planner.build_start_trajectory(
                                                sil_grid, p, route, height, max_vel, max_acc,
                                                start_yaw=yaw, target_yaw=res.get('selected_yaw'),
                                            )
                                            if traj is not None:
                                                self.assertIs(traj.grid, sil_grid)
                                                planner.start_trajectory(traj, sim_t, tail)
                                                traj_validated_safe_mask = sil_grid.safe().copy()
                                        else:
                                            if len(handovers) >= 1:
                                                break

                                    if planner.trajectory is not None:
                                        planner.maybe_submit_handover(
                                            sim_t, sil_grid, p, yaw, height, max_vel, max_acc,
                                        )
                                    else:
                                        start_pt = p[:2].copy()
                                        c_cur = sil_grid.cell(start_pt)
                                        if not (sil_grid.inside(c_cur) and sil_grid.safe()[c_cur]):
                                            esc = sil_grid.nearest_safe(start_pt, max_dist=0.12, obs_grid=obs_grid)
                                            if esc is not None:
                                                start_pt = esc
                                        planner.submit_route_plan(
                                            sil_grid, start_pt, None, heading_hint=yaw,
                                        )
                                        # Wait briefly for sync-like startup plan if first idle cycle
                                        if step < 20 and planner.worker_busy():
                                            wait_dl = time.monotonic() + 0.15
                                            while planner.worker_busy() and time.monotonic() < wait_dl:
                                                time.sleep(0.005)

                            # 50 Hz Defense-2 check + reference integration
                            if braking:
                                spd = float(np.linalg.norm(v[:2]))
                                if spd <= max_acc * dt + 1e-4:
                                    v[:2] = 0.0
                                    braking = False
                                else:
                                    v[:2] = v[:2] * max(0.0, spd - max_acc * dt) / spd
                                p[:2] = p[:2] + v[:2] * dt
                            elif planner.trajectory is not None:
                                traj = planner.trajectory
                                elapsed = max(0.0, sim_t - planner.trajectory_started)
                                p_ref, v_ref, _ = traj.sample(min(elapsed, traj.duration))
                                p_cmd = np.array([float(p_ref[0]), float(p_ref[1]), height], dtype=float)
                                v_cmd = np.array([float(v_ref[0]), float(v_ref[1]), 0.0], dtype=float)

                                ok_corr, corr_reason = bspline_cruise_corridor_safe(
                                    obs_grid, sil_grid, traj, elapsed, p, p_cmd, v,
                                    max_acc, bounds, fence,
                                    reaction_s=float(sil_cfg.get('braking_reaction_s', 0.10)),
                                )
                                if not ok_corr:
                                    live_safe = sil_grid.safe()
                                    shrank = (
                                        traj_validated_safe_mask is not None
                                        and bool(np.any(traj_validated_safe_mask & (~live_safe)))
                                    )
                                    if corr_reason == 'SPLINE_REMAINING_UNSAFE' and shrank:
                                        genuine_map_replans += 1
                                        planner.clear_motion('GENUINE_MAP_REPLAN')
                                        braking = True
                                    else:
                                        false_corridor_trips += 1
                                        self.fail(
                                            f'{tier_name} false Defense-2 corridor trip: reason={corr_reason}, '
                                            f'p={p[:2].round(3).tolist()}, v={v[:2].round(3).tolist()}, '
                                            f'shrank={shrank}'
                                        )

                                if not braking:
                                    spd_ref = float(np.linalg.norm(v_cmd[:2]))
                                    wanted_yaw = math.atan2(v_cmd[1], v_cmd[0]) if spd_ref > 0.035 else yaw_ref
                                    yaw_ref = heading_reference(yaw, wanted_yaw, yaw_ref, dt, 0.0, rate=0.65, lead=0.25)
                                    # Realistic 50 Hz closed-loop tracking with light inner-loop lag
                                    p[:2] = p[:2] + 0.55 * (p_cmd[:2] - p[:2]) + 0.45 * v_cmd[:2] * dt
                                    v[:2] = v_cmd[:2].copy()
                                    dy = math.atan2(math.sin(yaw_ref - yaw), math.cos(yaw_ref - yaw))
                                    yaw = math.atan2(math.sin(yaw + np.clip(dy, -0.65 * dt, 0.65 * dt)),
                                                     math.cos(yaw + np.clip(dy, -0.65 * dt, 0.65 * dt)))

                                    if elapsed >= traj.duration and float(np.linalg.norm(p[:2] - traj.end[:2])) <= 0.12:
                                        sil_grid.visit(p)
                                        planner.trajectory = None
                                        planner.trajectory_id = None
                                        traj_validated_safe_mask = None

                            # Strict bounds & physical ground-truth clearance checks every 50 Hz tick
                            self.assertTrue(
                                bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3],
                                f'{tier_name}: out of bounds p={p[:2].tolist()}',
                            )
                            clr = sil_sim_core.clearance(p, boxes, room_min, room_max, body_radius)
                            min_clr = min(min_clr, float(clr))
                            self.assertGreater(clr, 0.0, f'{tier_name}: collision at p={p[:2].tolist()}, clr={clr:.4f}')

                        self.assertEqual(driver.ego_bspline_count, 0)
                        self.assertGreaterEqual(
                            len(handovers), 1,
                            f'{tier_name}: expected >= 1 C2 handover, got {len(handovers)}, '
                            f'stats={planner.handover_stats}, min_clr={min_clr:.3f}',
                        )
                        self.assertEqual(false_corridor_trips, 0)
                        self.assertGreaterEqual(valid_views, 5, f'{tier_name}: too few valid views ({valid_views})')
                        self.assertEqual(
                            stale_view_drops, 0,
                            f'{tier_name}: unexpected stale view drops={stale_view_drops} (last={last_view_err})',
                        )
                        p95_ms = float(np.percentile(list(planner.plan_ms_history), 95)) if planner.plan_ms_history else 0.0
                        tier_summaries.append({
                            'tier': tier_name,
                            'max_vel': max_vel,
                            'handovers': len(handovers),
                            'max_dp': max_dp,
                            'max_dv': max_dv,
                            'max_da': max_da,
                            'min_clr_m': round(min_clr, 4),
                            'plan_p95_ms': round(p95_ms, 2),
                            'genuine_replans': genuine_map_replans,
                            'false_corridor_trips': false_corridor_trips,
                            'valid_views': valid_views,
                            'stale_view_drops': stale_view_drops,
                            'wall_s': round(time.monotonic() - wall_started, 2),
                            'sim_s': round(sim_t - sim_start, 2),
                        })
                finally:
                    planner.shutdown()
                    driver.destroy_node()

        for row in tier_summaries:
            print('PHASE2_TIER_OK', json.dumps(row, ensure_ascii=False), flush=True)

    def test_04_ego_map_only_cpu_sanity(self):
        cam = _make_depth_camera()
        fx, fy, cx, cy = sil_sim_core.intrinsics(cam)
        renderer = sil_sim_core.DepthRenderer(cam, seed=204)
        boxes = [{'id': 'pillar', 'center': [1.1, 0.2, 1.0], 'size': [0.4, 0.4, 2.0]}]
        room_min = [-2.2, -2.2, 0.0]
        room_max = [2.2, 2.2, 2.5]

        env = {
            'PHASE2_HEIGHT': 0.40,
            'PHASE2_MAX_VEL': 0.20,
            'PHASE2_MAX_ACC': 0.25,
            'PHASE2_INFLATION': 0.15,
            'PHASE2_FENCE': 3.0,
            'PHASE2_REVISION': 'p2_cpu',
            'PHASE2_USE_SIM_TIME': 'true',
            'PHASE2_CAM_WIDTH': cam['width'],
            'PHASE2_CAM_HEIGHT': cam['height'],
            'PHASE2_FX': fx,
            'PHASE2_FY': fy,
            'PHASE2_CX': cx,
            'PHASE2_CY': cy,
            'PHASE2_CAM_NEAR': cam['near'],
            'PHASE2_CAM_FAR': cam['far'],
            'PHASE2_SKIP_PIXEL': 2,
        }
        driver = self.Driver('phase2_t04_cpu')
        try:
            with EgoProcessRunner(env) as runner:
                sim_ms = 500_000
                sim_t = sim_ms / 1000.0
                _wait_for_ego_subscriptions(driver, runner, sim_t, timeout_s=15.0)
                p = np.array([-0.5, 0.0, 0.40], dtype=float)
                R = np.eye(3)

                # Warm up map output first
                for step in range(25):
                    sim_ms += 50
                    sim_t = sim_ms / 1000.0
                    driver.publish_clock_and_odom(sim_t, p, np.zeros(3), R)
                    if step % 2 == 0:
                        d, o, cr = renderer.render(p, R, boxes, room_min, room_max)
                        driver.publish_depth_and_pose(sim_t, d, o, cr, cam['width'], cam['height'])
                    self._rclpy.spin_once(driver, timeout_sec=0.02)

                pids = _find_proc_pids('ego_planner_node')
                self.assertEqual(len(pids), 1, f'Expected 1 ego_planner_node PID, got {pids}')
                self.assertEqual(_find_proc_pids('traj_server'), [])
                ego_pid = pids[0]

                cpu_t0 = _proc_cpu_seconds(ego_pid)
                wall_t0 = time.monotonic()
                for step in range(150):
                    sim_ms += 20
                    sim_t = sim_ms / 1000.0
                    driver.publish_clock_and_odom(sim_t, p, np.zeros(3), R)
                    if step % 5 == 0:
                        d, o, cr = renderer.render(p, R, boxes, room_min, room_max)
                        driver.publish_depth_and_pose(sim_t, d, o, cr, cam['width'], cam['height'])
                    self._rclpy.spin_once(driver, timeout_sec=0.02)
                wall_t1 = time.monotonic()
                cpu_t1 = _proc_cpu_seconds(ego_pid)

                wall_dt = max(1e-3, wall_t1 - wall_t0)
                cpu_pct = 100.0 * (cpu_t1 - cpu_t0) / wall_dt
                self.assertGreater(cpu_pct, 0.0)
                self.assertLess(cpu_pct, 80.0, f'Map-only ego_planner_node CPU too high: {cpu_pct:.1f}%')
                self.assertGreaterEqual(driver.map_ready_count, 1)
                self.assertEqual(driver.ego_bspline_count, 0)
                print(
                    f'PHASE2_TEST04_CPU_OK pid={ego_pid} cpu_pct={cpu_pct:.2f}% wall_s={wall_dt:.2f} '
                    f'views={len(driver.view_msgs)} map_ready={driver.map_ready_count}',
                    flush=True,
                )
        finally:
            driver.destroy_node()


if __name__ == '__main__':
    unittest.main()
