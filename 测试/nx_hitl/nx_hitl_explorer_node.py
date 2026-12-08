#!/usr/bin/env python3
"""NX HITL SIL continuous-handover controller driving REAL PX4 via MAVROS with interactive Web UI.

State machine (manual-first, never auto-explores or auto-lands on OFFBOARD):
  WAIT_MAVROS -> IDLE
    [起飞悬停] -> TAKEOFF -> HOVER (holds altitude indefinitely)
    [开始探索] -> INITIAL_SCAN (once) -> EXPLORING -> (on complete) HOVER
    [终止探索] -> braking -> HOVER
    [降落]     -> LANDING (AUTO.LAND) -> IDLE
    [复位]     -> resets exploration stats/trail/grid visits without exiting node
"""
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import rclpy
from mavros_msgs.msg import PositionTarget, State
from mavros_msgs.srv import CommandBool, SetMode
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import BatteryState, CompressedImage
from std_msgs.msg import Empty, String

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parents[1]
_DEV_ROOT = _PKG_ROOT.parent
for _p in (
    _DEV_ROOT / 'exp1_rf' / '程序文件',
    _DEV_ROOT / '3.实飞测试' / '程序文件',
    _PKG_ROOT / '程序文件',
    _HERE,
):
    if _p.is_dir():
        if str(_p) in sys.path:
            sys.path.remove(str(_p))
        sys.path.insert(0, str(_p))

from field_grid import ObservedGrid
from nx_hitl_web import NxHitlWebServer
from search_heading import heading_reference
from sil_grid_adapter import RealFlightSilGrid
from sil_handover_planner import SilHandoverPlanner, wrap, hydrate_trajectory
from sil_realflight_node import (
    PublishJitterTracker,
    trajectory_yaw_reference,
    bspline_cruise_corridor_status,
    compute_near_safety_window_s,
    physical_braking_line_allowed,
    spline_horizon_safe,
)


def _quat_to_yaw(qx, qy, qz, qw):
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


SPEED_PROFILES = {
    'tier1': {
        'label': '低速首飞 (0.20 m/s)',
        'max_vel': 0.20,
        'max_acc': 0.25,
        'max_jerk': 0.6,
        'continuous_horizon_m': 2.5,
        'handover_explore_lead_min_s': 0.45,
        'viewpoint_spacing_m': 0.45,
        'chain_two_viewpoints': False,
        'yaw_max_rate_rad_s': 0.65,
        'yaw_max_acc_rad_s2': 0.80,
    },
    'tier2': {
        'label': '中速巡航 (0.35 m/s)',
        'max_vel': 0.35,
        'max_acc': 0.40,
        'max_jerk': 1.0,
        'continuous_horizon_m': 3.2,
        'handover_explore_lead_min_s': 0.45,
        'viewpoint_spacing_m': 0.55,
        'chain_two_viewpoints': True,
        'yaw_max_rate_rad_s': 0.85,
        'yaw_max_acc_rad_s2': 1.20,
    },
    'tier3': {
        'label': '进阶连续 (0.50 m/s)',
        'max_vel': 0.50,
        'max_acc': 0.55,
        'max_jerk': 1.4,
        'continuous_horizon_m': 3.8,
        'handover_explore_lead_min_s': 0.50,
        'viewpoint_spacing_m': 0.60,
        'chain_two_viewpoints': True,
        'yaw_max_rate_rad_s': 1.00,
        'yaw_max_acc_rad_s2': 1.50,
    },
    'tier4': {
        'label': 'HITL 高速 (0.80 m/s)',
        'max_vel': 0.80,
        'max_acc': 0.90,
        'max_jerk': 2.0,
        'continuous_horizon_m': 4.5,
        'handover_explore_lead_min_s': 0.60,
        'viewpoint_spacing_m': 0.70,
        'chain_two_viewpoints': True,
        'yaw_max_rate_rad_s': 1.20,
        'yaw_max_acc_rad_s2': 2.00,
    },
}


class NxHitlExplorerNode(Node):
    def __init__(self):
        super().__init__('nx_hitl_explorer_node')

        self.speed_tier = os.environ.get('HITL_SPEED_TIER', 'tier2')
        if self.speed_tier not in SPEED_PROFILES:
            self.speed_tier = 'tier2'
        prof = SPEED_PROFILES[self.speed_tier]
        self.height = float(os.environ.get('HITL_HEIGHT', '1.0'))
        self.max_vel = float(os.environ.get('HITL_MAX_VEL', str(prof['max_vel'])))
        self.max_acc = float(os.environ.get('HITL_MAX_ACC', str(prof['max_acc'])))
        self.inflation = float(os.environ.get('HITL_INFLATION', '0.25'))
        self.body_radius = float(os.environ.get('HITL_BODY_RADIUS', '0.20'))
        self.bounds = [float(x) for x in os.environ.get('HITL_BOUNDS', '-1.3,-1.1,5.9,6.1').split(',')]
        self.fence = float(os.environ.get('HITL_FENCE', '7.0'))
        self.resolution = float(os.environ.get('HITL_RES', '0.05'))
        self.revision = os.environ.get('PHASE2_REVISION', 'nx_hitl_v1')
        self.duration_s = float(os.environ.get('HITL_DURATION_S', '180.0'))
        self.complete_known_pct = float(os.environ.get('HITL_COMPLETE_KNOWN_PCT', '98.5'))
        self.complete_stall_s = float(os.environ.get('HITL_COMPLETE_STALL_S', '8.0'))
        self.complete_gain_eps = float(os.environ.get('HITL_COMPLETE_GAIN_EPS', '0.25'))
        self.planning_mode = os.environ.get('HITL_PLANNING_MODE', 'preplan')
        self.pure_exploration = os.environ.get('HITL_PURE_EXPLORE', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
        self.web_port = int(os.environ.get('HITL_WEB_PORT', '8175'))
        self.summary_path = os.environ.get('HITL_SUMMARY_PATH', '/root/sil_exp2_dev/hitl_logs/latest_summary.json')

        # Load physical virtual obstacle footprints for Web UI distinction (real body vs EGO inflation)
        self.scene_boxes_2d = []
        try:
            sc_path = Path(os.environ.get('HITL_SCENE_CFG', str(_DEV_ROOT / '1.软件在环' / '配置.json')))
            sc_cfg = json.loads(sc_path.read_text(encoding='utf-8-sig'))
            sx, sy = 0.0, 0.0
            if os.environ.get('HITL_SHIFT_TO_START', 'true').strip().lower() not in ('0', 'false', 'no'):
                st = sc_cfg.get('flight', {}).get('start', [0.0, 0.0])
                sx, sy = -float(st[0]), -float(st[1])
            for b in sc_cfg.get('scene', {}).get('boxes', []):
                cx, cy = float(b['center'][0]) + sx, float(b['center'][1]) + sy
                wx, wy = float(b['size'][0]) * 0.5, float(b['size'][1]) * 0.5
                self.scene_boxes_2d.append([round(cx - wx, 3), round(cy - wy, 3), round(cx + wx, 3), round(cy + wy, 3)])
        except Exception:
            pass

        cfg = json.loads((_PKG_ROOT / '配置.json').read_text(encoding='utf-8'))
        self.sil_cfg = dict(cfg['search']['sil_planner'])
        span_xy = min(self.bounds[2] - self.bounds[0], self.bounds[3] - self.bounds[1])
        soft_clearance_m = float(os.environ.get('HITL_SOFT_CLEARANCE_M', str(self.sil_cfg.get('soft_clearance_m', 0.10))))
        self.sil_cfg.update({
            'planning_mode': self.planning_mode,
            'trajectory_type': 'bspline',
            'continuous_handover': (self.planning_mode == 'preplan'),
            'look_while_flying': True,
            'no_directed_scan': True,
            'global_tour': True,
            'soft_clearance_m': soft_clearance_m,
            'max_jerk': prof['max_jerk'],
            'max_vel': self.max_vel,
            'handover_explore_lead_min_s': prof['handover_explore_lead_min_s'],
            'viewpoint_spacing_m': prof['viewpoint_spacing_m'],
            'minimum_view_gain': float(os.environ.get('HITL_MIN_VIEW_GAIN', '4.5')),
            'continuous_horizon_m': prof['continuous_horizon_m'],
            'chain_two_viewpoints': prof['chain_two_viewpoints'],
            'chain_max_turn_deg': float(os.environ.get('HITL_CHAIN_MAX_TURN_DEG', '100.0')),
            'resolution': self.resolution,
            'bounds_m': list(self.bounds),
            'pure_exploration_mode': True,
        })
        self.sil_cfg.pop('soft_clearance_margin_m', None)
        yp_init = dict(self.sil_cfg.get('yaw_planner') or {})
        yp_init['max_rate_rad_s'] = float(prof['yaw_max_rate_rad_s'])
        yp_init['max_acc_rad_s2'] = float(prof['yaw_max_acc_rad_s2'])
        self.sil_cfg['yaw_planner'] = yp_init

        self.sil_grid = RealFlightSilGrid(self.sil_cfg, height=self.height, body_radius=self.body_radius)
        self.planner = SilHandoverPlanner(
            self.sil_cfg,
            use_process_pool=True,
            on_fallback=self._on_handover_fallback,
            on_no_window=self._on_handover_no_window,
        )
        warm_ok = self.planner.warmup(timeout_s=25.0)
        self.get_logger().info(f'SIL spawn worker warmed={warm_ok} pid={self.planner.worker_pid}')

        self.lock = threading.RLock()
        self.mav_connected = False
        self.mav_armed = False
        self.mav_mode = ''
        self.batt_v = 0.0
        self.batt_pct = 0.0

        self.z0 = None
        self.p = None
        self.v = np.zeros(3, dtype=float)
        self.yaw = 0.0
        self.yaw_ref = 0.0
        self.yaw_rate_ref = 0.0
        self.yaw_acc_ref = 0.0
        self.yaw_reference_limited = False
        self.last_yaw_output_wall = None
        self.last_odom_wall = 0.0
        self.last_view_wall = 0.0
        self.obs_grid = None
        self.view_count = 0
        self.map_ready_count = 0
        self.stale_view_drops = 0

        # Interactive flight state machine
        self.phase = 'WAIT_MAVROS'
        self.takeoff_requested = False
        self.offboard_stream_start = None
        self.last_arm_req_wall = 0.0
        self.hover_p = None
        self.scan_origin = None
        self.scan_accum = 0.0
        self.scan_done = False
        self.explore_started_wall = None
        self.mission_dist_m = 0.0
        self.mission_elapsed_s = 0.0
        self.mission_max_speed = 0.0
        self._last_mission_tick_wall = None
        self.braking = False
        self.brake_started_wall = 0.0
        self.brake_p = None
        self.brake_after_phase = 'EXPLORING'
        self.backoff_target = None
        self.idle_traj_fail_streak = 0
        self.traj_validated_safe_mask = None
        self.traj_from_stop = True
        self.speed_scale = 1.0
        self.soft_slowdown_ticks = 0
        self.empty_plan_streak = 0
        self.empty_plan_first_wall = None
        self.last_known_progress_wall = None
        self.last_known_progress_pct = 0.0
        self.last_corridor_clear_wall = 0.0
        self.last_plan_reason = ''
        self.last_plan_route_len = -1
        self.near_window_s = 1.5
        self._last_empty_log_wall = 0.0
        self._known_pct_cache = (-1, 0.0)
        self._p95_cache = (0, None, 250.0)
        self._corridor_full_safe_cache = (None, -1)
        self.target_hint = None
        self.target_token = 0
        self.target_down_seen = False
        self.target_down_last_wall = 0.0
        self.target_found = False
        self.target_servo_start = None

        self.handovers = []
        self.max_dp = 0.0
        self.max_dv = 0.0
        self.max_da = 0.0
        self.max_track_err = 0.0
        self.corridor_replans = 0
        self.near_corridor_brakes = 0
        self.false_corridor_trips = 0
        self.soft_graze_reasons = {'TANGENTIAL_BRAKING_LINE_UNSAFE': 0, 'LIVE_LINE_UNSAFE': 0}
        self.chained_routes_count = 0
        self.last_visit_pos = None
        self.jitter = PublishJitterTracker()
        self.last_log_wall = 0.0
        self.trail = deque(maxlen=500)
        self.recent_events = deque(maxlen=30)
        self._map_snapshot = {'w': 0, 'h': 0, 'bounds': list(self.bounds), 'boxes': self.scene_boxes_2d, 'cells': []}
        self._cam_jpegs = {'front': None, 'down': None}

        # Background thread for /nav/navigation_view JSON parsing + ObservedGrid decoding
        self._view_stop = threading.Event()
        self._view_event = threading.Event()
        self._pending_view_lock = threading.Lock()
        self._pending_view_raw = None
        self._view_thread = threading.Thread(target=self._view_worker_loop, daemon=True, name='nx_view_decode')
        self._view_thread.start()

        self.sp_pub = self.create_publisher(PositionTarget, '/mavros/setpoint_raw/local', 10)
        self.arm_cli = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.mode_cli = self.create_client(SetMode, '/mavros/set_mode')

        qos_be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        qos_1 = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(State, '/mavros/state', self._on_state, 10)
        self.create_subscription(Odometry, '/mavros/local_position/odom', self._on_odom, qos_be)
        self.create_subscription(BatteryState, '/mavros/battery', self._on_battery, qos_be)
        self.create_subscription(String, '/nav/navigation_view', self._on_view, qos_1)
        self.create_subscription(Empty, '/nav/map_ready', self._on_map_ready, 10)
        self.create_subscription(CompressedImage, '/nav/cam_front_jpeg', self._on_cam_front, qos_1)
        self.create_subscription(CompressedImage, '/nav/cam_down_jpeg', self._on_cam_down, qos_1)
        self.create_subscription(String, '/nav/target_det', self._on_target_det, 10)

        self.create_timer(0.02, self._control_tick)
        self.create_timer(0.20, self._search_tick)

        self.web = NxHitlWebServer(
            self._web_state, self._web_map, self._web_cmd, get_cam_fn=self._web_cam, port=self.web_port,
        )
        self.web.start()
        self._log_event(f'Web 控制台已就绪: http://0.0.0.0:{self.web_port}/ (手动按钮模式)')
        self.get_logger().info(
            f'NxHitlExplorer ready: frontend=codex_3x3_yaw_bspline bounds={self.bounds} res={self.resolution} '
            f'v={self.max_vel} a={self.max_acc} h={self.height} '
            f'soft_clearance_m={self.sil_cfg["soft_clearance_m"]} web=:{self.web_port}'
        )

    def _log_event(self, text):
        ts = time.strftime('%H:%M:%S')
        self.recent_events.append(f'[{ts}] {text}')

    def _on_handover_fallback(self, payload):
        tid = payload.get('old_traj_id')
        src = payload.get('source') or '-'
        reason = payload.get('reason') or '-'
        parts = [f'[HO_FALLBACK] traj=#{tid} src={src} reason={reason}']
        for key in (
            'build_status', 'error', 'plan_reason', 'skip_reason',
            'remaining_s', 'build_ms', 'late_ms', 'track_err_m',
            'speed_scale', 'retry_scheduled', 'early_check', 'new_map_ver',
        ):
            val = payload.get(key)
            if val not in (None, ''):
                parts.append(f'{key}={val}')
        self.get_logger().info(' '.join(parts))

    def _on_handover_no_window(self, info):
        self.get_logger().info(
            f'[HO_NO_WINDOW] traj=#{info.get("traj_id")} src={info.get("source")} '
            f'elapsed={info.get("elapsed_s")}s dur={info.get("duration_s")}s '
            f'rem={info.get("remaining_s")}s lead={info.get("lead_s")}s '
            f'skip={info.get("skip_reason")}'
        )

    def _now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cam_front(self, msg):
        self._cam_jpegs['front'] = bytes(msg.data)

    def _on_cam_down(self, msg):
        self._cam_jpegs['down'] = bytes(msg.data)

    def _web_cam(self, name):
        return self._cam_jpegs.get(name)

    def _on_target_det(self, msg):
        try:
            det = json.loads(msg.data)
        except Exception:
            return
        with self.lock:
            self.target_down_seen = bool(det.get('down', False))
            if self.target_down_seen:
                self.target_down_last_wall = time.monotonic()
            if self.pure_exploration or self.target_found:
                return
            pt = det.get('point')
            if pt is not None and (det.get('front') or det.get('down')):
                p_new = np.array([float(pt[0]), float(pt[1])], dtype=float)
                if self.target_hint is None or float(np.linalg.norm(p_new - self.target_hint)) > 0.15:
                    self.target_token += 1
                    msg_t = (
                        f'发现 ET10 目标 ({("下视" if det.get("down") else "前视")}) @ {p_new.round(2).tolist()} -> 抢占接近'
                    )
                    self._log_event(msg_t)
                    self.get_logger().info(msg_t)
                self.target_hint = p_new

    def _on_state(self, msg):
        with self.lock:
            self.mav_connected = bool(msg.connected)
            self.mav_armed = bool(msg.armed)
            self.mav_mode = str(msg.mode)

    def _on_battery(self, msg):
        with self.lock:
            self.batt_v = float(msg.voltage)
            self.batt_pct = float(msg.percentage) * 100.0

    def _on_odom(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        vel = msg.twist.twist.linear
        with self.lock:
            if self.z0 is None:
                self.z0 = float(pos.z)
            self.p = np.array([float(pos.x), float(pos.y), float(pos.z) - self.z0], dtype=float)
            self.v = np.array([float(vel.x), float(vel.y), float(vel.z)], dtype=float)
            self.yaw = _quat_to_yaw(ori.x, ori.y, ori.z, ori.w)
            self.last_odom_wall = time.monotonic()
            if not self.trail or math.hypot(self.p[0] - self.trail[-1][0], self.p[1] - self.trail[-1][1]) >= 0.08:
                self.trail.append([round(float(self.p[0]), 3), round(float(self.p[1]), 3)])

    def _on_map_ready(self, _msg):
        self.map_ready_count += 1

    def _on_view(self, msg):
        with self._pending_view_lock:
            self._pending_view_raw = (msg.data, self._now_sec())
        self._view_event.set()

    def _view_worker_loop(self):
        while not self._view_stop.is_set():
            if not self._view_event.wait(timeout=0.2):
                continue
            self._view_event.clear()
            with self._pending_view_lock:
                item = self._pending_view_raw
                self._pending_view_raw = None
            if item is None:
                continue
            raw, stamp = item
            try:
                view = json.loads(raw)
                obs = ObservedGrid(view, self.revision, self.height, self.inflation, stamp)
            except (ValueError, TypeError, KeyError):
                with self.lock:
                    self.stale_view_drops += 1
                continue
            with self.lock:
                self.obs_grid = obs
                self.sil_grid.sync_from_observed_grid(obs)
                self.view_count += 1
                self.last_view_wall = time.monotonic()
                g_copy = self.sil_grid.g.copy()
                safe_copy = self.sil_grid.safe().copy()
            vis = np.where(g_copy == -1, -1, np.where(g_copy == 1, 1, np.where(safe_copy, 0, 2))).astype(np.int8)
            step = max(1, int(max(vis.shape) // 160))
            sub = vis[::step, ::step]
            self._map_snapshot = {
                'w': int(sub.shape[0]),
                'h': int(sub.shape[1]),
                'bounds': list(self.bounds),
                'boxes': self.scene_boxes_2d,
                'cells': sub.astype(int).ravel().tolist(),
            }

    def _web_map(self):
        return self._map_snapshot

    def _web_state(self):
        with self.lock:
            traj = self.planner.trajectory
            traj_pts = []
            if traj is not None and traj.duration > 0.0:
                n_s = max(10, min(50, int(traj.duration / 0.15)))
                for k in range(n_s + 1):
                    p_s, _, _ = traj.sample(traj.duration * k / float(n_s))
                    traj_pts.append([round(float(p_s[0]), 3), round(float(p_s[1]), 3)])
            known_pct = 100.0 * float((self.sil_grid.g != -1).sum()) / max(1, self.sil_grid.g.size)
            free_pct = 100.0 * float((self.sil_grid.g == 0).sum()) / max(1, self.sil_grid.g.size)
            p95_ms = float(np.percentile(list(self.planner.plan_ms_history), 95)) if self.planner.plan_ms_history else 0.0
            elapsed = self.mission_elapsed_s
            avg_speed = (self.mission_dist_m / self.mission_elapsed_s) if self.mission_elapsed_s > 0.1 else 0.0
            return {
                'phase': self.phase,
                'braking': self.braking,
                'mav_connected': self.mav_connected,
                'mav_armed': self.mav_armed,
                'mav_mode': self.mav_mode,
                'batt_v': self.batt_v,
                'batt_pct': self.batt_pct,
                'p': self.p.round(3).tolist() if self.p is not None else None,
                'v': self.v.round(3).tolist(),
                'yaw': float(self.yaw),
                'speed': float(np.linalg.norm(self.v[:2])),
                'avg_speed': round(float(avg_speed), 3),
                'max_speed': round(float(self.mission_max_speed), 3),
                'mission_dist_m': round(float(self.mission_dist_m), 2),
                'speed_scale': round(float(self.speed_scale), 2),
                'speed_tier': self.speed_tier,
                'max_vel': self.max_vel,
                'max_acc': self.max_acc,
                'codex_build': '8-local3x3-yaw-bspline',
                'local_view_refinement': dict(self.sil_cfg.get('local_view_refinement', {})),
                'yaw_planner': dict(self.sil_cfg.get('yaw_planner', {})),
                'local_refinement_result': self.planner.last_policy_status.get('local_refinement'),
                'yaw_reference_limited': self.yaw_reference_limited,
                'yaw_reference': [self.yaw_ref, self.yaw_rate_ref, self.yaw_acc_ref],
                'yaw_spline_active': getattr(traj, 'yaw_trajectory', None) is not None,
                'planning_mode': self.planning_mode,
                'pure_exploration': self.pure_exploration,
                'target_hint': self.target_hint.round(2).tolist() if self.target_hint is not None else None,
                'target_found': self.target_found,
                'max_track_err_m': round(self.max_track_err, 4),
                'known_pct': round(known_pct, 2),
                'free_pct': round(free_pct, 2),
                'views': self.view_count,
                'handover_stats': self.planner.handover_stats,
                'publish_jitter': self.jitter.summary(),
                'plan_p95_ms': round(p95_ms, 2),
                'corridor_replans': self.corridor_replans,
                'corridor_detours': dict(self.planner.corridor_detour_stats),
                'false_corridor_trips': self.false_corridor_trips,
                'soft_slowdown_ticks': self.soft_slowdown_ticks,
                'traj_time_offset': round(float(self.planner.trajectory_time_offset), 3),
                'map_version': int(self.sil_grid.version),
                'cover_version': int(self.sil_grid.cover_version),
                'plan_reason': self.last_plan_reason,
                'empty_plan_streak': self.empty_plan_streak,
                'elapsed_s': round(elapsed, 1),
                'trail': list(self.trail),
                'traj_pts': traj_pts,
                'recent_events': list(self.recent_events),
            }

    def _web_cmd(self, req):
        action = str((req or {}).get('action', ''))
        with self.lock:
            if action == 'set_codex_options':
                if self.mav_armed or self.phase != 'IDLE':
                    return {'ok': False, 'error': '优化开关仅可在 IDLE 未解锁时修改'}
                for key in ('local_view_refinement', 'yaw_planner'):
                    if type(req.get(key)) is not bool:
                        return {'ok': False, 'error': '优化开关必须为布尔值'}
                self.planner.clear_motion('CODEX_OPTIONS_CHANGED')
                for key in ('local_view_refinement', 'yaw_planner'):
                    for settings in (self.sil_cfg, self.sil_grid.s, self.planner.cfg):
                        settings.setdefault(key, {})['enabled'] = req[key]
                self._log_event('Codex 优化开关已更新')
                return {'ok': True, 'msg': '优化开关已更新'}
            if action == 'takeoff_hover':
                if not self.mav_connected or self.p is None:
                    return {'ok': False, 'error': 'MAVROS 未连接或无里程计'}
                self.hover_p = np.array([self.p[0], self.p[1], self.height], dtype=float)
                self.yaw_ref = float(self.yaw)
                self.yaw_rate_ref = self.yaw_acc_ref = 0.0
                self.yaw_reference_limited = False
                self.last_yaw_output_wall = None
                self.takeoff_requested = True
                self.offboard_stream_start = time.monotonic()
                if self.phase in ('IDLE', 'LANDING'):
                    self.phase = 'TAKEOFF' if (self.mav_armed and self.mav_mode == 'OFFBOARD') else 'IDLE'
                self._log_event('命令: 起飞悬停 (切 OFFBOARD 解锁并悬停于 %.2fm)' % self.height)
                return {'ok': True, 'msg': '正在切 OFFBOARD 解锁并起飞悬停...'}

            if action == 'start_explore':
                if self.phase not in ('HOVER',):
                    return {'ok': False, 'error': f'当前阶段 {self.phase} 不可开始探索，请先起飞悬停'}
                self.planner.clear_motion('START_EXPLORE')
                self.sil_grid._target_approach_history.clear()
                self.backoff_target = None
                self.empty_plan_streak = 0
                self.empty_plan_first_wall = None
                self.last_known_progress_wall = None
                self.last_known_progress_pct = 0.0
                self.last_corridor_clear_wall = 0.0
                self.last_plan_reason = ''
                self.last_plan_route_len = -1
                self.speed_scale = 1.0
                self.mission_dist_m = 0.0
                self.mission_elapsed_s = 0.0
                self.mission_max_speed = 0.0
                self._last_mission_tick_wall = None
                if not self.scan_done:
                    self.scan_origin = np.array([self.p[0], self.p[1], self.height], dtype=float)
                    self.scan_accum = 0.0
                    self.phase = 'INITIAL_SCAN'
                    self._log_event('命令: 开始探索 -> 先执行 360° 初始扫描')
                    return {'ok': True, 'msg': '已开始探索（先执行 360° 初始扫描）'}
                self.explore_started_wall = time.monotonic()
                self.phase = 'EXPLORING'
                self._log_event('命令: 开始探索 -> 直接进入 EXPLORING')
                return {'ok': True, 'msg': '已进入自主探索 (EXPLORING)'}

            if action == 'stop_explore':
                if self.phase in ('INITIAL_SCAN', 'EXPLORING', 'TARGET_SERVO'):
                    self.planner.clear_motion('USER_STOP_EXPLORE')
                    self.backoff_target = None
                    if self.phase in ('INITIAL_SCAN', 'TARGET_SERVO'):
                        self.phase = 'EXPLORING'
                    self.braking = True
                    self.brake_started_wall = time.monotonic()
                    self.brake_p = np.array([self.p[0], self.p[1], self.height], dtype=float)
                    self.brake_after_phase = 'HOVER'
                    self.hover_p = self.brake_p.copy()
                    self._save_summary('USER_STOP_EXPLORE')
                    self._log_event('命令: 终止探索 -> 原地刹停并保持悬停')
                    return {'ok': True, 'msg': '已终止探索，保持原地悬停'}
                return {'ok': True, 'msg': f'当前已在 {self.phase}'}

            if action == 'land':
                self.takeoff_requested = False
                self.planner.clear_motion('USER_LAND')
                self.braking = False
                self.backoff_target = None
                self._save_summary('USER_LAND')
                self._request_mode('AUTO.LAND')
                self.phase = 'LANDING'
                self._log_event('命令: 降落 (AUTO.LAND)')
                return {'ok': True, 'msg': '已下发 AUTO.LAND 降落指令'}

            if action == 'set_config':
                if self.phase not in ('IDLE', 'HOVER'):
                    return {'ok': False, 'error': f'当前阶段 {self.phase} 锁定参数，请先终止探索或在 IDLE/HOVER 下调节'}
                changed = []
                tier = req.get('speed_tier')
                if tier in SPEED_PROFILES:
                    prof = SPEED_PROFILES[tier]
                    self.speed_tier = tier
                    self.max_vel = float(prof['max_vel'])
                    self.max_acc = float(prof['max_acc'])
                    for settings in (self.sil_cfg, self.sil_grid.s, self.planner.cfg):
                        settings['max_vel'] = self.max_vel
                        yp = dict(settings.get('yaw_planner') or {})
                        yp['max_rate_rad_s'] = float(prof['yaw_max_rate_rad_s'])
                        yp['max_acc_rad_s2'] = float(prof['yaw_max_acc_rad_s2'])
                        settings['yaw_planner'] = yp
                    for k in ('max_jerk', 'continuous_horizon_m', 'handover_explore_lead_min_s', 'viewpoint_spacing_m', 'chain_two_viewpoints'):
                        self.sil_cfg[k] = prof[k]
                        self.sil_grid.s[k] = prof[k]
                        self.planner.cfg[k] = prof[k]
                    changed.append(f'速度={prof["label"]}')
                pm = req.get('planning_mode')
                if pm in ('sync', 'preplan'):
                    self.planning_mode = pm
                    self.sil_cfg['planning_mode'] = pm
                    self.sil_cfg['continuous_handover'] = (pm == 'preplan')
                    self.planner.planning_mode = pm
                    self.planner.handover_enabled = (pm == 'preplan')
                    self.planner.cfg['planning_mode'] = pm
                    self.planner.cfg['continuous_handover'] = (pm == 'preplan')
                    changed.append('模式=' + ('异步连续(C2)' if pm == 'preplan' else '同步规划(逐段停稳)'))
                if 'pure_exploration' in req:
                    self.pure_exploration = bool(req['pure_exploration'])
                    changed.append('任务=' + ('纯探索' if self.pure_exploration else '完整搜寻(ET10)'))
                if 'yaw_planner' in req:
                    yp_on = bool(req['yaw_planner'])
                    for settings in (self.sil_cfg, self.sil_grid.s, self.planner.cfg):
                        settings.setdefault('yaw_planner', {})['enabled'] = yp_on
                    self.planner.clear_motion('YAW_MODE_CHANGED')
                    changed.append('航向=' + ('偏航转头' if yp_on else '跟航线方向'))
                if changed:
                    msg_c = '参数已更新: ' + ' / '.join(changed)
                    self._log_event(msg_c)
                    self.get_logger().info(msg_c)
                    return {'ok': True, 'msg': msg_c}
                return {'ok': False, 'error': '无有效参数变更'}

            if action == 'reset':
                if self.phase in ('INITIAL_SCAN', 'EXPLORING', 'TAKEOFF', 'TARGET_SERVO'):
                    return {'ok': False, 'error': '请先终止探索或降落后再复位'}
                self.planner.clear_motion('USER_RESET')
                self.planner.handover_stats = {'eligible': 0, 'attempted': 0, 'committed': 0, 'fallbacks': {}, 'last': None}
                self.planner.corridor_detour_stats = {
                    'far_shrink_seen': 0, 'requested': 0, 'submitted': 0,
                    'committed': 0, 'failed': 0, 'blocked_worker_busy': 0, 'blocked_no_window': 0,
                }
                self.planner.plan_ms_history.clear()
                self.sil_grid.visits[:] = 0
                self.sil_grid.cover[:] = False
                self.sil_grid.cover_version += 1
                self.handovers.clear()
                self.max_dp = self.max_dv = self.max_da = self.max_track_err = 0.0
                self.corridor_replans = self.near_corridor_brakes = self.false_corridor_trips = self.soft_slowdown_ticks = 0
                self.soft_graze_reasons = {'TANGENTIAL_BRAKING_LINE_UNSAFE': 0, 'LIVE_LINE_UNSAFE': 0}
                self.chained_routes_count = 0
                self.empty_plan_streak = 0
                self.empty_plan_first_wall = None
                self.last_known_progress_wall = None
                self.last_known_progress_pct = 0.0
                self.last_corridor_clear_wall = 0.0
                self.last_plan_reason = ''
                self.last_plan_route_len = -1
                self.target_hint = None
                self.target_token = 0
                self.target_down_seen = False
                self.target_down_last_wall = 0.0
                self.target_found = False
                self.target_servo_start = None
                self.sil_grid._target_approach_history.clear()
                self.scan_done = False
                self.scan_accum = 0.0
                self.explore_started_wall = None
                self.mission_dist_m = 0.0
                self.mission_elapsed_s = 0.0
                self.mission_max_speed = 0.0
                self._last_mission_tick_wall = None
                self.last_visit_pos = None
                self.trail.clear()
                self.backoff_target = None
                self.speed_scale = 1.0
                if not self.mav_armed:
                    self.phase = 'IDLE'
                    self.takeoff_requested = False
                self._log_event('命令: 复位完成（已清空统计、航迹与探索进度）')
                return {'ok': True, 'msg': '复位完成，可开始新一轮测试'}

        return {'ok': False, 'error': 'unknown action'}

    def _send_setpoint(self, p_rel, v_cmd, a_cmd, yaw, yaw_rate=0.0):
        z_world = float(p_rel[2]) + (self.z0 if self.z0 is not None else 0.0)
        msg = PositionTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
        msg.type_mask = 0
        msg.position.x = float(p_rel[0])
        msg.position.y = float(p_rel[1])
        msg.position.z = z_world
        msg.velocity.x = float(v_cmd[0])
        msg.velocity.y = float(v_cmd[1])
        msg.velocity.z = float(v_cmd[2])
        msg.acceleration_or_force.x = float(a_cmd[0])
        msg.acceleration_or_force.y = float(a_cmd[1])
        msg.acceleration_or_force.z = float(a_cmd[2])
        msg.yaw = float(yaw)
        msg.yaw_rate = float(yaw_rate)
        self.sp_pub.publish(msg)
        self.jitter.mark()

    def _request_mode(self, custom_mode):
        if self.mode_cli.service_is_ready():
            req = SetMode.Request()
            req.custom_mode = custom_mode
            self.mode_cli.call_async(req)

    def _request_arm(self, value):
        if self.arm_cli.service_is_ready():
            req = CommandBool.Request()
            req.value = bool(value)
            self.arm_cli.call_async(req)

    def _submit_idle_route(self, p, yaw):
        if self.obs_grid is None or self.planner.worker_busy():
            return False
        start_pt = p[:2].copy()
        c0 = self.sil_grid.cell(start_pt)
        if not (self.sil_grid.inside(c0) and self.sil_grid.safe()[c0]):
            esc = self.sil_grid.nearest_safe(start_pt, max_dist=0.18, obs_grid=self.obs_grid)
            if esc is not None:
                start_pt = esc
        tgt = None if (self.pure_exploration or self.target_found) else self.target_hint
        self.yaw_rate_ref = self.yaw_acc_ref = 0.0
        self.yaw_reference_limited = False
        return bool(self.planner.submit_route_plan(
            self.sil_grid, start_pt, tgt, heading_hint=yaw,
            motion={'height': self.height, 'max_vel': self.max_vel, 'max_acc': self.max_acc,
                    'yaw_state': [float(self.yaw_ref), 0.0, 0.0]}))

    def _save_summary(self, reason):
        elapsed = self.mission_elapsed_s if self.mission_elapsed_s > 0.0 else (
            (time.monotonic() - self.explore_started_wall) if self.explore_started_wall else 0.0
        )
        avg_speed = (self.mission_dist_m / self.mission_elapsed_s) if self.mission_elapsed_s > 0.1 else 0.0
        p95_ms = float(np.percentile(list(self.planner.plan_ms_history), 95)) if self.planner.plan_ms_history else 0.0
        known_pct = 100.0 * float((self.sil_grid.g != -1).sum()) / max(1, self.sil_grid.g.size)
        free_pct = 100.0 * float((self.sil_grid.g == 0).sum()) / max(1, self.sil_grid.g.size)
        summary = {
            'reason': reason,
            'codex_build': '8-local3x3-yaw-bspline',
            'local_view_refinement': dict(self.sil_cfg.get('local_view_refinement', {})),
            'yaw_planner': dict(self.sil_cfg.get('yaw_planner', {})),
            'elapsed_explore_s': round(elapsed, 2),
            'mission_dist_m': round(self.mission_dist_m, 2),
            'avg_speed_mps': round(avg_speed, 3),
            'max_speed_mps': round(self.mission_max_speed, 3),
            'bounds_m': self.bounds,
            'resolution': self.resolution,
            'max_vel': self.max_vel,
            'max_acc': self.max_acc,
            'handovers_committed': len(self.handovers),
            'handover_stats': self.planner.handover_stats,
            'max_dp': self.max_dp,
            'max_dv': self.max_dv,
            'max_da': self.max_da,
            'max_track_err_m': round(self.max_track_err, 4),
            'plan_p95_ms': round(p95_ms, 2),
            'known_pct': round(known_pct, 2),
            'free_pct': round(free_pct, 2),
            'views': self.view_count,
            'map_version': int(self.sil_grid.version),
            'cover_version': int(self.sil_grid.cover_version),
            'soft_clearance_m': float(self.sil_cfg.get('soft_clearance_m', 0.10)),
            'chain_two_viewpoints': bool(self.sil_cfg.get('chain_two_viewpoints', False)),
            'chained_routes_count': self.chained_routes_count,
            'last_plan_reason': self.last_plan_reason,
            'stale_view_drops': self.stale_view_drops,
            'corridor_replans': self.near_corridor_brakes,
            'near_corridor_brakes': self.near_corridor_brakes,
            'corridor_detours': dict(self.planner.corridor_detour_stats),
            'false_corridor_trips': self.false_corridor_trips,
            'soft_slowdown_ticks': self.soft_slowdown_ticks,
            'soft_graze_reasons': dict(self.soft_graze_reasons),
            'publish_jitter': self.jitter.summary(),
        }
        print('NX_HITL_SUMMARY ' + json.dumps(summary, ensure_ascii=False), flush=True)
        try:
            p_out = Path(self.summary_path)
            p_out.parent.mkdir(parents=True, exist_ok=True)
            p_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        except OSError:
            pass

    def _control_tick(self):
        now = self._now_sec()
        wall = time.monotonic()

        with self.lock:
            if not self.mav_connected or self.p is None or wall - self.last_odom_wall > 1.0:
                if wall - self.last_log_wall >= 2.0:
                    self.last_log_wall = wall
                    self.get_logger().info(f'[WAIT_MAVROS] connected={self.mav_connected} has_odom={self.p is not None}')
                return

            p = self.p.copy()
            v = self.v.copy()
            yaw = float(self.yaw)

            if self.phase in ('EXPLORING', 'TARGET_SERVO'):
                spd_xy = float(np.linalg.norm(v[:2]))
                if self._last_mission_tick_wall is not None:
                    dt_m = max(0.0, min(0.2, wall - self._last_mission_tick_wall))
                    self.mission_elapsed_s += dt_m
                    self.mission_dist_m += spd_xy * dt_m
                self._last_mission_tick_wall = wall
                if spd_xy > self.mission_max_speed:
                    self.mission_max_speed = spd_xy
            else:
                self._last_mission_tick_wall = None

            if self.phase == 'WAIT_MAVROS':
                self.hover_p = np.array([p[0], p[1], self.height], dtype=float)
                self.yaw_ref = yaw
                self.phase = 'IDLE'
                msg_s = f'MAVROS 已连接 (mode={self.mav_mode} armed={self.mav_armed} batt={self.batt_v:.1f}V), 进入 IDLE 待命'
                self._log_event(msg_s)
                self.get_logger().info(msg_s)

            if self.phase == 'LANDING':
                if not self.mav_armed:
                    self.phase = 'IDLE'
                    self.takeoff_requested = False
                    self._log_event('已落地并上锁 -> IDLE 待命')
                    self.get_logger().info('Landed and disarmed -> IDLE')
                return

            if self.phase == 'IDLE':
                # Always stream a gentle hover setpoint so OFFBOARD can be entered cleanly on demand,
                # but NEVER auto-arm or auto-explore unless user clicks 起飞悬停.
                target_sp = self.hover_p if self.hover_p is not None else np.array([p[0], p[1], self.height], dtype=float)
                self._send_setpoint(target_sp, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)
                if self.mav_mode == 'OFFBOARD' and self.mav_armed:
                    if self.hover_p is None:
                        self.hover_p = np.array([p[0], p[1], self.height], dtype=float)
                    self.takeoff_requested = False
                    self.phase = 'TAKEOFF'
                    self._log_event('已解锁进入 OFFBOARD -> 起飞至 %.2fm 悬停' % self.height)
                    self.get_logger().info('Armed in OFFBOARD -> TAKEOFF')
                    return
                if self.takeoff_requested and self.offboard_stream_start is not None:
                    if wall - self.offboard_stream_start >= 1.5 and wall - self.last_arm_req_wall >= 1.5:
                        self.last_arm_req_wall = wall
                        if self.mav_mode != 'OFFBOARD':
                            self._request_mode('OFFBOARD')
                        elif not self.mav_armed:
                            self._request_arm(True)
                if wall - self.last_log_wall >= 3.0:
                    self.last_log_wall = wall
                    js = self.jitter.summary()
                    self.get_logger().info(
                        f'[IDLE] mode={self.mav_mode} armed={self.mav_armed} views={self.view_count} '
                        f'p=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) jit_p99={js.get("p99_ms")}'
                    )
                return

            # If operator manually exits OFFBOARD or disarms in air, return safely to IDLE
            if self.mav_mode != 'OFFBOARD' or not self.mav_armed:
                self.planner.clear_motion('EXIT_OFFBOARD')
                self.braking = False
                self.takeoff_requested = False
                self.phase = 'IDLE'
                self._log_event(f'检测到飞控退出 OFFBOARD ({self.mav_mode}/armed={self.mav_armed}) -> 回到 IDLE')
                return

            if self.phase == 'TAKEOFF':
                self._send_setpoint(self.hover_p, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)
                if abs(p[2] - self.height) <= 0.15:
                    self.hover_p = np.array([p[0], p[1], self.height], dtype=float)
                    self.phase = 'HOVER'
                    self._log_event(f'已到达悬停高度 {p[2]:.2f}m -> HOVER（请点击“开始探索”或“降落”）')
                    self.get_logger().info(f'Reached takeoff height {p[2]:.2f}m -> HOVER')
                return

            if self.phase == 'HOVER':
                self.speed_scale = 1.0
                self._send_setpoint(self.hover_p, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)
                if wall - self.last_log_wall >= 3.0:
                    self.last_log_wall = wall
                    self.get_logger().info(
                        f'[HOVER] p=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) |v|={np.linalg.norm(v[:2]):.2f} views={self.view_count}'
                    )
                return

            if self.phase == 'INITIAL_SCAN':
                yaw_rate = 0.70
                self.yaw_ref = wrap(self.yaw_ref + yaw_rate * 0.02)
                self.scan_accum += yaw_rate * 0.02
                self._send_setpoint(self.scan_origin, np.zeros(3), np.zeros(3), self.yaw_ref, yaw_rate)
                c0 = self.sil_grid.cell(p[:2])
                safe_cnt = int(self.sil_grid.safe().sum())
                if wall - self.last_log_wall >= 2.0:
                    self.last_log_wall = wall
                    self.get_logger().info(
                        f'[INITIAL_SCAN] scan={math.degrees(self.scan_accum):.0f}deg views={self.view_count} safe={safe_cnt}'
                    )
                if (self.obs_grid is not None and safe_cnt >= 60 and self.scan_accum >= 2.0 * math.pi
                        and self.sil_grid.inside(c0)
                        and (self.sil_grid.safe()[c0] or self.sil_grid.nearest_safe(p[:2], 0.15, obs_grid=self.obs_grid) is not None)):
                    self.scan_done = True
                    self.phase = 'EXPLORING'
                    self.explore_started_wall = wall
                    self.last_known_progress_wall = None
                    self.last_known_progress_pct = 0.0
                    self._log_event(f'初始扫描完成 (safe={safe_cnt}) -> EXPLORING')
                    self.get_logger().info(f'INITIAL_SCAN done (safe_cells={safe_cnt}) -> EXPLORING')
                return

            if self.phase == 'TARGET_SERVO':
                if self.target_hint is None:
                    self.hover_p = np.array([p[0], p[1], self.height], dtype=float)
                    self.phase = 'HOVER'
                    return
                if not self.target_down_seen and (wall - self.target_down_last_wall > 1.5):
                    self.target_servo_start = None
                    self.phase = 'EXPLORING'
                    msg_lost = '[TARGET_SERVO] 下视丢失目标 >1.5s -> 返回 EXPLORING'
                    self._log_event(msg_lost)
                    self.get_logger().info(msg_lost)
                    self._send_setpoint(
                        np.array([p[0], p[1], self.height], dtype=float),
                        np.zeros(3), np.zeros(3), self.yaw_ref, 0.0,
                    )
                    return
                d_vec = self.target_hint - p[:2]
                d_norm = float(np.linalg.norm(d_vec))
                if d_norm > 0.05:
                    u = d_vec / d_norm
                    spd_s = min(0.22, 0.9 * d_norm)
                    p_next_xy = p[:2] + u * min(d_norm, 0.12)
                    v_cmd_s = np.array([u[0] * spd_s, u[1] * spd_s, 0.0], dtype=float)
                else:
                    p_next_xy = self.target_hint[:2]
                    v_cmd_s = np.zeros(3, dtype=float)
                in_bounds = (
                    self.bounds[0] <= p_next_xy[0] <= self.bounds[2]
                    and self.bounds[1] <= p_next_xy[1] <= self.bounds[3]
                    and float(np.max(np.abs(p_next_xy))) < float(self.fence) - 0.3
                )
                line_ok = (
                    self.obs_grid is not None
                    and in_bounds
                    and bool(self.obs_grid.line(p[:2], p_next_xy))
                    and bool(self.obs_grid.line(p[:2], self.target_hint))
                    and physical_braking_line_allowed(
                        self.obs_grid, p, v, self.max_acc, self.bounds, self.fence,
                        reaction_s=float(self.sil_cfg.get('braking_reaction_s', 0.10)),
                    )
                )
                if not line_ok:
                    self.target_servo_start = None
                    self.braking = True
                    self.brake_started_wall = wall
                    self.brake_p = np.array([p[0], p[1], self.height], dtype=float)
                    self.brake_after_phase = 'EXPLORING'
                    self.phase = 'EXPLORING'
                    msg_b = '[TARGET_SERVO] 走廊或刹停线受阻 -> 制动并退回 EXPLORING'
                    self._log_event(msg_b)
                    self.get_logger().warn(msg_b)
                    self._send_setpoint(self.brake_p, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)
                    return
                self._send_setpoint(
                    np.array([p_next_xy[0], p_next_xy[1], self.height], dtype=float),
                    v_cmd_s, np.zeros(3), self.yaw_ref, 0.0,
                )
                if d_norm <= 0.18 and self.target_down_seen:
                    if self.target_servo_start is None:
                        self.target_servo_start = wall
                        self._log_event(f'ET10 已居中 (误差 {d_norm:.2f}m)，开始悬停确认 2.0s...')
                    elif wall - self.target_servo_start >= 2.0:
                        self.target_found = True
                        self._save_summary('TARGET_FOUND')
                        self.hover_p = np.array([self.target_hint[0], self.target_hint[1], self.height], dtype=float)
                        self.phase = 'HOVER'
                        msg_f = f'ET10 目标搜寻成功！已居中悬停 2.0s @ {self.target_hint.round(2).tolist()} -> HOVER'
                        self._log_event(msg_f)
                        self.get_logger().info(msg_f)
                else:
                    self.target_servo_start = None
                return

            # EXPLORING phase
            if self.braking:
                meas_spd = float(np.linalg.norm(v[:2]))
                self._send_setpoint(self.brake_p, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)
                if meas_spd <= 0.08 or (wall - self.brake_started_wall >= 1.2):
                    self.braking = False
                    if self.brake_after_phase == 'HOVER':
                        self.hover_p = np.array([p[0], p[1], self.height], dtype=float)
                        self.phase = 'HOVER'
                return
            # Check if downward camera captured ET10 directly underneath with clear corridor -> switch to TARGET_SERVO
            if (not self.pure_exploration and not self.target_found and self.target_hint is not None
                    and self.target_down_seen
                    and self.bounds[0] <= self.target_hint[0] <= self.bounds[2]
                    and self.bounds[1] <= self.target_hint[1] <= self.bounds[3]
                    and self.obs_grid is not None
                    and bool(self.obs_grid.line(p[:2], self.target_hint))):
                self.planner.clear_motion('ENTER_TARGET_SERVO')
                self.target_servo_start = None
                self.phase = 'TARGET_SERVO'
                msg_ts = f'下视捕获 ET10 @ {self.target_hint.round(2).tolist()} -> 进入视觉伺服居中'
                self._log_event(msg_ts)
                self.get_logger().info(msg_ts)
                return

            if self.duration_s > 0.0 and self.explore_started_wall is not None:
                if wall - self.explore_started_wall >= self.duration_s:
                    self.planner.clear_motion('DURATION_REACHED')
                    self._save_summary('DURATION_REACHED')
                    self.hover_p = np.array([p[0], p[1], self.height], dtype=float)
                    self.phase = 'HOVER'
                    self._log_event('达到探索时长上限 -> 切回 HOVER 悬停等待')
                    return

            if self._known_pct_cache[0] == self.sil_grid.version:
                known_pct_now = self._known_pct_cache[1]
            else:
                known_pct_now = 100.0 * float((self.sil_grid.g != -1).sum()) / max(1, self.sil_grid.g.size)
                self._known_pct_cache = (self.sil_grid.version, known_pct_now)
            if self.last_known_progress_wall is None or known_pct_now >= self.last_known_progress_pct + self.complete_gain_eps:
                self.last_known_progress_pct = known_pct_now
                self.last_known_progress_wall = wall
            if (
                (self.pure_exploration or self.target_hint is None)
                and self.complete_known_pct > 0.0
                and known_pct_now >= self.complete_known_pct
                and self.last_known_progress_wall is not None
                and (wall - self.last_known_progress_wall) >= self.complete_stall_s
                and (len(self.handovers) >= 1 or self.mission_dist_m >= 2.0)
            ):
                stall_s = wall - self.last_known_progress_wall
                self.planner.clear_motion('EXPLORATION_COMPLETE_SATURATED')
                self.braking = True
                self.brake_started_wall = wall
                self.brake_p = np.array([p[0], p[1], self.height], dtype=float)
                self.brake_after_phase = 'HOVER'
                self.hover_p = self.brake_p.copy()
                self._save_summary('EXPLORATION_COMPLETE')
                msg_done = (
                    f'探索收敛完成 (known={known_pct_now:.2f}%, stall={stall_s:.1f}s) -> 平滑刹停并切回 HOVER'
                )
                self._log_event(msg_done)
                self.get_logger().info(msg_done)
                self._send_setpoint(self.brake_p, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)
                return

            # Smooth backoff if aircraft drifted onto obstacle inflation edge
            if self.planner.trajectory is None and self.obs_grid is not None:
                c0 = self.sil_grid.cell(p[:2])
                in_safe = bool(self.sil_grid.inside(c0) and self.sil_grid.safe()[c0])
                if self.backoff_target is not None:
                    bt_c = self.sil_grid.cell(self.backoff_target)
                    if not (self.sil_grid.inside(bt_c) and self.sil_grid.safe()[bt_c]):
                        self.backoff_target = None
                if self.backoff_target is not None:
                    d_vec = self.backoff_target - p[:2]
                    d_norm = float(np.linalg.norm(d_vec))
                    if d_norm <= 0.06 and in_safe:
                        msg_ok = f'退回安全区完成 p={p[:2].round(2).tolist()}'
                        self._log_event(msg_ok)
                        self.get_logger().info(msg_ok)
                        self.backoff_target = None
                        self.idle_traj_fail_streak = 0
                    else:
                        u = d_vec / max(d_norm, 1e-6)
                        spd_b = min(0.20, max(0.08, 0.8 * d_norm))
                        p_step = p[:2] + u * min(d_norm, 0.12)
                        self._send_setpoint(
                            np.array([p_step[0], p_step[1], self.height], dtype=float),
                            np.array([u[0] * spd_b, u[1] * spd_b, 0.0], dtype=float),
                            np.zeros(3), self.yaw_ref, 0.0,
                        )
                        return
                if self.backoff_target is None and not in_safe:
                    esc = self.sil_grid.nearest_safe(p[:2], max_dist=0.55, obs_grid=self.obs_grid)
                    if esc is None:
                        esc = self.sil_grid.nearest_safe(p[:2], max_dist=0.55, obs_grid=None)
                    if esc is None:
                        esc = self.sil_grid.find_inflation_band_escape(p[:2], max_dist=0.55)
                    if esc is not None:
                        self.backoff_target = np.asarray(esc, dtype=float)[:2]
                        msg_bk = f'膨胀边缘退回: {p[:2].round(2).tolist()} -> {self.backoff_target.round(2).tolist()}'
                        self._log_event(msg_bk)
                        self.get_logger().info(msg_bk)
                        d_vec = self.backoff_target - p[:2]
                        d_norm = float(np.linalg.norm(d_vec))
                        u = d_vec / max(d_norm, 1e-6)
                        spd_b = min(0.20, max(0.08, 0.8 * d_norm))
                        p_step = p[:2] + u * min(d_norm, 0.12)
                        self._send_setpoint(
                            np.array([p_step[0], p_step[1], self.height], dtype=float),
                            np.array([u[0] * spd_b, u[1] * spd_b, 0.0], dtype=float),
                            np.zeros(3), self.yaw_ref, 0.0,
                        )
                        return
                elif self.backoff_target is None and in_safe and self.idle_traj_fail_streak >= 2:
                    esdf_arr = self.sil_grid.esdf_obs()[0]
                    cur_clr = float(esdf_arr[c0])
                    if cur_clr < 0.14:
                        safe_m = self.sil_grid.safe()
                        r_c = max(2, int(math.ceil(0.35 / self.sil_grid.res)))
                        best_pt = None
                        best_clr = cur_clr + 0.06
                        for dx_c in range(-r_c, r_c + 1):
                            for dy_c in range(-r_c, r_c + 1):
                                cc = (c0[0] + dx_c, c0[1] + dy_c)
                                if not self.sil_grid.inside(cc) or not safe_m[cc]:
                                    continue
                                clr_c = float(esdf_arr[cc])
                                if clr_c <= best_clr:
                                    continue
                                pt_c = self.sil_grid.point(cc)
                                if float(np.linalg.norm(pt_c - p[:2])) <= 0.35 and self.sil_grid.line(p[:2], pt_c, safe_m):
                                    best_clr = clr_c
                                    best_pt = pt_c
                        if best_pt is not None:
                            self.backoff_target = np.asarray(best_pt, dtype=float)[:2]
                            self.idle_traj_fail_streak = 0
                            msg_nb = f'贴边起步解锁退让: {p[:2].round(2).tolist()} -> {self.backoff_target.round(2).tolist()} (esdf {cur_clr:.2f}->{best_clr:.2f}m)'
                            self._log_event(msg_nb)
                            self.get_logger().info(msg_nb)
                            return

            if self.last_visit_pos is None or float(np.linalg.norm(p[:2] - self.last_visit_pos)) >= 0.40:
                self.sil_grid.visit(p, yaw=yaw)
                self.last_visit_pos = p[:2].copy()

            if self.planner.trajectory is None:
                polled = self.planner.poll_route_plan()
                if polled is not None:
                    res, _ = polled
                    route = res.get('route') or []
                    plan_reason = str(res.get('reason') or '')
                    self.last_plan_reason = plan_reason
                    self.last_plan_route_len = len(route)
                    if route:
                        traj = hydrate_trajectory(res.get('traj_payload'), self.sil_grid)
                        tail = res.get('route_tail', [])
                        if traj is not None and (not traj.remaining_safe(0.0)
                                or np.linalg.norm(traj.sample(0.0)[0][:2] - p[:2]) > 0.14):
                            self._log_event('起步规划结果过期：地图或起点变化，重新规划')
                            traj = None
                        if traj is None:
                            self.idle_traj_fail_streak += 1
                        if traj is not None:
                            self.idle_traj_fail_streak = 0
                            self.planner.start_trajectory(traj, now, tail)
                            if res.get('target_approach'):
                                self.sil_grid.record_target_approach_entry(res['target_approach'])
                            self.traj_validated_safe_mask = self.sil_grid.safe().copy()
                            self.traj_from_stop = True
                            self.speed_scale = 1.0
                            self.empty_plan_streak = 0
                            self.empty_plan_first_wall = None
                            pol_st = res.get('policy_status') or {}
                            chained_info = pol_st.get('tour_continued_vp2') or pol_st.get('chained_second')
                            if chained_info:
                                self.chained_routes_count += 1
                            ch_tag = f' +vp2({chained_info.get("dist_m", 0.0)}m)' if chained_info else ''
                            pts_in = getattr(traj, 'input_points_count', '?')
                            cons_n = getattr(traj, 'consumed', '?')
                            msg_s = (
                                f'Started B-spline traj #{self.planner.trajectory_id} dur={traj.duration:.2f}s '
                                f'end={traj.end[:2].round(2).tolist()} route_len={len(route)} '
                                f'pts={pts_in} consumed={cons_n} tail={len(tail)}{ch_tag} reason={plan_reason}'
                            )
                            self._log_event(msg_s)
                            self.get_logger().info(msg_s)
                    else:
                        c0 = self.sil_grid.cell(p[:2])
                        in_safe = bool(self.sil_grid.inside(c0) and self.sil_grid.safe()[c0])
                        map_age = (wall - self.last_view_wall) if self.last_view_wall > 0.0 else 999.0
                        corridor_age = (wall - self.last_corridor_clear_wall) if self.last_corridor_clear_wall > 0.0 else 999.0
                        can_complete = (
                            plan_reason == 'SEARCH_EXHAUSTED'
                            and self.planner.pending_handover is None
                            and not self.planner.worker_busy()
                            and self.obs_grid is not None
                            and map_age <= 1.5
                            and in_safe
                            and corridor_age >= 2.0
                            and (len(self.handovers) >= 1 or self.mission_dist_m >= 1.0)
                        )
                        if can_complete:
                            if self.empty_plan_first_wall is None:
                                self.empty_plan_first_wall = wall
                            self.empty_plan_streak += 1
                            if self.empty_plan_streak >= 5 and (wall - self.empty_plan_first_wall) >= 1.5:
                                self._save_summary('EXPLORATION_COMPLETE')
                                self.hover_p = np.array([p[0], p[1], self.height], dtype=float)
                                self.phase = 'HOVER'
                                self._log_event(
                                    f'探索完成 (EXPLORATION_COMPLETE, streak={self.empty_plan_streak}, '
                                    f'map_v={self.sil_grid.version}) -> 切回 HOVER'
                                )
                                return
                        else:
                            self.empty_plan_streak = 0
                            self.empty_plan_first_wall = None
                            if wall - self._last_empty_log_wall >= 1.0:
                                self._last_empty_log_wall = wall
                                self.get_logger().info(
                                    f'[EMPTY_ROUTE] reason={plan_reason} in_safe={in_safe} '
                                    f'map_age={map_age:.2f}s corridor_age={corridor_age:.2f}s '
                                    f'map_v={self.sil_grid.version} cover_v={self.sil_grid.cover_version}'
                                )
                if self.planner.trajectory is None:
                    self._submit_idle_route(p, yaw)

            if self.planner.trajectory is not None:
                tgt = None if (self.pure_exploration or self.target_found) else self.target_hint
                committed = self.planner.try_commit_handover(
                    now, self.sil_grid, p, yaw, self.max_vel,
                    target_hint=tgt,
                    target_token=(self.target_token if tgt is not None else None),
                    inputs_healthy=(self.obs_grid is not None),
                    speed_scale=self.speed_scale,
                    yaw_tracking_healthy=not self.yaw_reference_limited,
                )
                if committed is not None:
                    self.handovers.append(committed)
                    self.max_dp = max(self.max_dp, float(committed['dp']))
                    self.max_dv = max(self.max_dv, float(committed['dv']))
                    self.max_da = max(self.max_da, float(committed['da']))
                    self.traj_validated_safe_mask = self.sil_grid.safe().copy()
                    self.traj_from_stop = False
                    self.speed_scale = 1.0
                    self.empty_plan_streak = 0
                    self.empty_plan_first_wall = None
                    p_meta = committed.get('plan_meta') or {}
                    pol_st = (p_meta.get('policy_status') or {}) if isinstance(p_meta, dict) else {}
                    ch_info = pol_st.get('tour_continued_vp2') or pol_st.get('chained_second')
                    if ch_info:
                        self.chained_routes_count += 1
                    ch_tag = f' +vp2({ch_info.get("dist_m", 0.0)}m)' if ch_info else ''
                    msg_s = (
                        f'C2 HANDOVER #{len(self.handovers)} src={committed["source"]}{ch_tag} '
                        f'dp={committed["dp"]:.2e} dv={committed["dv"]:.2e} da={committed["da"]:.2e}'
                    )
                    self._log_event(msg_s)
                    self.get_logger().info(msg_s)

                traj = self.planner.trajectory
                elapsed = self.planner.logical_elapsed(now)
                p_ref, v_ref, a_ref = traj.sample(min(elapsed, traj.duration))
                p_cmd = np.array([float(p_ref[0]), float(p_ref[1]), self.height], dtype=float)
                track_err = float(np.linalg.norm(p_cmd[:2] - p[:2]))
                self.max_track_err = max(self.max_track_err, track_err)

                hist = self.planner.plan_ms_history
                hist_key = (len(hist), self.planner.last_plan_ms)
                if hist_key == self._p95_cache[:2]:
                    p95_ms = self._p95_cache[2]
                else:
                    p95_ms = float(np.percentile(list(hist), 95)) if hist else 250.0
                    self._p95_cache = (hist_key[0], hist_key[1], p95_ms)
                map_age_s = (wall - self.last_view_wall) if self.last_view_wall > 0.0 else 0.25
                near_win_s = compute_near_safety_window_s(
                    v, self.max_acc,
                    reaction_s=float(self.sil_cfg.get('braking_reaction_s', 0.10)),
                    map_age_s=map_age_s,
                    plan_p95_ms=p95_ms,
                )
                self.near_window_s = near_win_s

                corr_key = (self.planner.trajectory_id, self.sil_grid.version)
                if corr_key == self._corridor_full_safe_cache and self.obs_grid is not None:
                    ref_xy = p_cmd[:2]
                    if (not np.all(np.isfinite(np.r_[p[:2], ref_xy]))
                            or not self.bounds[0] <= ref_xy[0] <= self.bounds[2]
                            or not self.bounds[1] <= ref_xy[1] <= self.bounds[3]
                            or float(np.max(np.abs(ref_xy))) >= float(self.fence) - 0.3):
                        hard_safe, corr_reason, far_shrink = False, 'REF_OUT_OF_BOUNDS', False
                    elif not self.obs_grid.line(p[:2], ref_xy):
                        hard_safe, corr_reason, far_shrink = False, 'LIVE_LINE_UNSAFE', False
                    else:
                        hard_safe, corr_reason, far_shrink = True, 'OK', False
                else:
                    hard_safe, corr_reason, far_shrink = bspline_cruise_corridor_status(
                        self.obs_grid, self.sil_grid, traj, elapsed, p, p_cmd, v,
                        self.max_acc, self.bounds, self.fence,
                        reaction_s=float(self.sil_cfg.get('braking_reaction_s', 0.10)),
                        near_window_s=near_win_s,
                    )
                    if hard_safe and not far_shrink:
                        self._corridor_full_safe_cache = corr_key
                    else:
                        self._corridor_full_safe_cache = (None, -1)
                if far_shrink:
                    self.planner.corridor_detour_stats['far_shrink_seen'] += 1
                    if self.planning_mode == 'preplan':
                        if self.planner.request_corridor_detour(now, self.sil_grid.version):
                            msg_d = f'远端地图收缩 (v={self.sil_grid.version}, near={near_win_s:.2f}s) -> 在线 C2 改道'
                            self._log_event(msg_d)
                            self.get_logger().info(msg_d)
                        self.planner.maybe_submit_corridor_detour(
                            now, self.sil_grid, p, yaw, self.height, self.max_vel, self.max_acc,
                            near_window_s=near_win_s,
                            target_hint=tgt,
                            target_token=(self.target_token if tgt is not None else None),
                        )
                if not hard_safe:
                    live_safe = self.sil_grid.safe()
                    shrank = (
                        self.traj_validated_safe_mask is not None
                        and bool(np.any(self.traj_validated_safe_mask & (~live_safe)))
                    )
                    if corr_reason == 'SPLINE_NEAR_UNSAFE' and shrank:
                        self.near_corridor_brakes += 1
                        self.corridor_replans = self.near_corridor_brakes
                        msg_r = f'Defense-2 near-window brake #{self.near_corridor_brakes} (near={near_win_s:.2f}s)'
                        self._log_event(msg_r)
                        self.get_logger().info(msg_r)
                    else:
                        self.false_corridor_trips += 1
                        self._log_event(f'Defense-2 hard brake: {corr_reason} shrank={shrank}')
                        self.get_logger().warn(f'Defense-2 hard brake: reason={corr_reason} shrank={shrank}')
                    self.last_corridor_clear_wall = wall
                    self.empty_plan_streak = 0
                    self.empty_plan_first_wall = None
                    self.planner.clear_motion('CORRIDOR_' + corr_reason)
                    self.braking = True
                    self.brake_started_wall = wall
                    self.brake_p = np.array([p[0], p[1], self.height], dtype=float)
                    self.brake_after_phase = 'EXPLORING'
                    self._send_setpoint(self.brake_p, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)
                    return

                self.speed_scale = 1.0
                v_cmd = np.array([float(v_ref[0]), float(v_ref[1]), 0.0], dtype=float)
                a_cmd = np.array([float(a_ref[0]), float(a_ref[1]), 0.0], dtype=float)

                delta_yaw = 0.02 if self.last_yaw_output_wall is None else wall - self.last_yaw_output_wall
                self.last_yaw_output_wall = wall
                pose_age = max(0.0, wall - self.last_odom_wall)
                yaw_limit = float(self.sil_cfg.get('yaw_planner', {}).get('max_rate_rad_s', 0.65))
                self.yaw_ref, self.yaw_rate_ref, self.yaw_acc_ref, self.yaw_reference_limited = trajectory_yaw_reference(
                    traj, elapsed, yaw, self.yaw_ref, delta_yaw, pose_age, yaw_limit)
                self._send_setpoint(p_cmd, v_cmd, a_cmd, self.yaw_ref, self.yaw_rate_ref)

                if elapsed >= traj.duration and float(np.linalg.norm(p[:2] - traj.end[:2])) <= 0.20:
                    self.sil_grid.visit(p, yaw=yaw)
                    self.planner.clear_motion('TRAJ_FINISHED')
                    self.traj_validated_safe_mask = None
                    self._submit_idle_route(p, yaw)
            else:
                self._send_setpoint(np.array([p[0], p[1], self.height], dtype=float), np.zeros(3), np.zeros(3), self.yaw_ref, 0.0)

            if wall - self.last_log_wall >= 2.0:
                self.last_log_wall = wall
                known_pct = 100.0 * float((self.sil_grid.g != -1).sum()) / max(1, self.sil_grid.g.size)
                js = self.jitter.summary()
                v_avg = (self.mission_dist_m / self.mission_elapsed_s) if self.mission_elapsed_s > 0.1 else 0.0
                dt_stats = self.planner.corridor_detour_stats
                yaw_err_deg = math.degrees(abs(math.atan2(math.sin(yaw - self.yaw_ref), math.cos(yaw - self.yaw_ref))))
                self.get_logger().info(
                    f'[EXPLORING] p=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) |v|={np.linalg.norm(v[:2]):.2f} '
                    f'v_avg={v_avg:.2f} scale={self.speed_scale:.2f} off={self.planner.trajectory_time_offset:.2f}s '
                    f'yaw={math.degrees(yaw):.0f}/{math.degrees(self.yaw_ref):.0f}deg(err={yaw_err_deg:.0f}deg) '
                    f'known={known_pct:.1f}% HO={len(self.handovers)} detour={dt_stats["committed"]}/{dt_stats["submitted"]} '
                    f'views={self.view_count} map_v={self.sil_grid.version} err_max={self.max_track_err:.3f}m jit_p99={js.get("p99_ms")}'
                )

    def _search_tick(self):
        if self.phase != 'EXPLORING' or self.braking:
            return
        now = self._now_sec()
        with self.lock:
            if self.p is None or self.obs_grid is None:
                return
            p = self.p.copy()
            yaw = float(self.yaw)
            tgt = None if (self.pure_exploration or self.target_found) else self.target_hint
            if self.planner.trajectory is not None:
                if self.planning_mode == 'preplan':
                    self.planner.maybe_submit_corridor_detour(
                        now, self.sil_grid, p, yaw, self.height, self.max_vel, self.max_acc,
                        near_window_s=self.near_window_s,
                        target_hint=tgt,
                        target_token=(self.target_token if tgt is not None else None),
                    )
                    self.planner.maybe_submit_handover(
                        now, self.sil_grid, p, yaw, self.height, self.max_vel, self.max_acc,
                        target_hint=tgt,
                        target_token=self.target_token if tgt is not None else None,
                        speed_scale=self.speed_scale,
                    )
            else:
                self._submit_idle_route(p, yaw)

    def shutdown(self):
        self._view_stop.set()
        self._view_event.set()
        self.web.stop()
        self.planner.shutdown()


def main():
    rclpy.init()
    node = NxHitlExplorerNode()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.005)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
