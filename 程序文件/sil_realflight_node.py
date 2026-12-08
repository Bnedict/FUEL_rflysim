"""Real-flight J200 (.207) navigator fusing EGO 3D mapping + SIL Iter 01-05 handover core.

Implements v1.2 contracts:
- Fix-3 & Fix-9: Two-tier Defense-2 guard:
    * B-spline cruise/handover: remaining_safe() + p->p_ref line + tangential physical
      braking line p -> p + v * (0.10 + ||v|| / (2 * max_acc))
    * DOWN_SERVO / stationary adjustment: full real-flight corridor_allowed()
- Fix-6: Ground-only pure_exploration_mode switch (bypasses only ET10 model & downward
  axes blockers; never bypasses FCU/VINS/map/battery/RC safety checks).
- Fix-7: Keeps base Navigator in phase == 'HOVER' during exploration/servo; overrides
  output() ONLY when phase == 'HOVER' and search_active, leaving TAKEOFF/BRAKING/LANDING
  untouched, with explicit DEPTH_OR_MAP_LOST watchdog inside output().
- Fix-8: Pre-warms spawn ProcessPoolExecutor on the ground before takeoff.
"""
from collections import deque
import json
import math
import time
import uuid
import numpy as np

from sil_core_loader import hull_free
from sil_grid_adapter import RealFlightSilGrid
from sil_handover_planner import SilHandoverPlanner, resolve_speed_tier, wrap, hydrate_trajectory


# ---------------------------------------------------------------------------
# Pure, ROS-free safety & ownership guards (directly unit-testable offline)
# ---------------------------------------------------------------------------

def should_take_output_ownership(phase, search_active):
    """Fix-7: Take over setpoint output ONLY in HOVER while search is active."""
    return bool(search_active) and str(phase) == 'HOVER'


def resolve_active_target_hint(front_metric_hint, hint_wall, token, now_wall, *,
                               pure_exploration=False, ttl_s=2.0):
    """Return consistent TTL-gated (target_point, target_token) shared by submit and commit."""
    if pure_exploration or front_metric_hint is None:
        return None, None
    pt = front_metric_hint.get('point') if isinstance(front_metric_hint, dict) else front_metric_hint
    if pt is None:
        return None, None
    age = float(now_wall) - float(hint_wall)
    if not (0.0 <= age <= float(ttl_s)):
        return None, None
    return pt, int(token)


def physical_braking_line_allowed(obs_grid, position, measured_v, max_acc, bounds, fence, reaction_s=0.10):
    """Fix-9: Verify tangential straight-line physical deceleration stays safe.

    Navigator.BRAKING decelerates linearly along current velocity v0. Checking
    p -> p + v * (reaction_s + ||v|| / (2 * max_acc)) guards curve-exit emergency
    braking without the overly conservative 0.25 s + ref double extrapolation.
    """
    if obs_grid is None or max_acc <= 0 or not math.isfinite(max_acc):
        return False
    p = np.asarray(position, dtype=float)[:2]
    v = np.asarray(measured_v, dtype=float)[:2]
    if not np.all(np.isfinite(np.r_[p, v])):
        return False
    speed = float(np.linalg.norm(v))
    stop_end = p + v * (float(reaction_s) + speed / (2.0 * float(max_acc)))
    if (not np.all(np.isfinite(stop_end))
            or not bounds[0] <= stop_end[0] <= bounds[2]
            or not bounds[1] <= stop_end[1] <= bounds[3]
            or float(np.max(np.abs(stop_end))) >= float(fence) - 0.3):
        return False
    return bool(obs_grid.line(p, stop_end))


def spline_horizon_safe(traj, elapsed, horizon_s, safe=None):
    """Exact de Casteljau convex-hull safety check over [elapsed, elapsed + horizon_s]."""
    if traj is None or not getattr(traj, 'pieces', None):
        return False
    t0 = max(0.0, float(elapsed))
    t1 = min(float(traj.duration), t0 + max(0.05, float(horizon_s)))
    if t1 <= t0 + 1e-9:
        return True
    safe_mask = traj.grid.safe() if safe is None else safe
    for start, T, c in traj.pieces:
        if start + T <= t0 + 1e-9 or start >= t1 - 1e-9:
            continue
        u0 = float(np.clip((t0 - start) / T, 0.0, 1.0))
        u1 = float(np.clip((t1 - start) / T, 0.0, 1.0))
        if u1 <= u0 + 1e-9:
            continue
        work = c.copy()
        if u0 > 1e-9:
            right = [work[-1]]
            while len(work) > 1:
                work = (1.0 - u0) * work[:-1] + u0 * work[1:]
                right.append(work[-1])
            work = np.array(right[::-1])
        if u1 < 1.0 - 1e-9:
            v = float(np.clip((u1 - u0) / max(1e-9, 1.0 - u0), 0.0, 1.0))
            left = [work[0]]
            while len(work) > 1:
                work = (1.0 - v) * work[:-1] + v * work[1:]
                left.append(work[0])
            work = np.array(left)
        if not hull_free(work, traj.grid, safe_mask):
            return False
    return True


def compute_near_safety_window_s(measured_v, max_acc, *, reaction_s=0.10, map_age_s=0.25, plan_p95_ms=300.0):
    """Dynamic near-term hard safety window from braking time + reaction + map age + planning p95."""
    v = np.asarray(measured_v, dtype=float)[:2]
    speed = float(np.linalg.norm(v)) if np.all(np.isfinite(v)) else 0.0
    t_brake = speed / max(0.10, float(max_acc))
    age = max(0.0, min(1.0, float(map_age_s)))
    # Physically derived worst-case replan budget: p95 + 2*control_dt(0.04s) + 0.08s margin.
    plan_worst_s = float(np.clip(float(plan_p95_ms) / 1000.0 + 0.12, 0.16, 0.90))
    return float(np.clip(float(reaction_s) + t_brake + age + plan_worst_s, 0.85, 2.80))


def bspline_cruise_corridor_status(obs_grid, sil_grid, traj, elapsed, position, p_ref,
                                   measured_v, max_acc, bounds, fence,
                                   *, reaction_s=0.10, near_window_s=1.5):
    """Tiered Defense-2 guard: distinguishes near-term hard danger vs far-term shrink warning.

    Returns:
      (hard_safe, reason, far_shrink)
      - hard_safe=False -> immediate brake/soft-graze decision
      - hard_safe=True, far_shrink=True -> near-term prefix is certified safe, trigger online C2 detour
    """
    if obs_grid is None or sil_grid is None or traj is None:
        return False, 'MAP_OR_TRAJ_MISSING', False
    t_now = max(0.0, float(elapsed))
    safe_mask = sil_grid.safe()
    full_safe = bool(traj.remaining_safe(t_now, safe=safe_mask))
    near_safe = True if full_safe else bool(spline_horizon_safe(traj, t_now, near_window_s, safe=safe_mask))
    if not near_safe:
        return False, 'SPLINE_NEAR_UNSAFE', False
    p = np.asarray(position, dtype=float)[:2]
    ref = np.asarray(p_ref, dtype=float)[:2]
    if (not np.all(np.isfinite(np.r_[p, ref]))
            or not bounds[0] <= ref[0] <= bounds[2]
            or not bounds[1] <= ref[1] <= bounds[3]
            or float(np.max(np.abs(ref))) >= float(fence) - 0.3):
        return False, 'REF_OUT_OF_BOUNDS', False
    if not obs_grid.line(p, ref):
        return False, 'LIVE_LINE_UNSAFE', (not full_safe)
    if not full_safe:
        return True, 'SPLINE_FAR_SHRINK', True
    return True, 'OK', False


def bspline_cruise_corridor_safe(obs_grid, sil_grid, traj, elapsed, position, p_ref,
                                 measured_v, max_acc, bounds, fence, reaction_s=0.10):
    """Fix-3 & Fix-9: Defense-2 guard for B-spline cruise and continuous handover."""
    if obs_grid is None or sil_grid is None or traj is None:
        return False, 'MAP_OR_TRAJ_MISSING'
    if not traj.remaining_safe(max(0.0, float(elapsed))):
        return False, 'SPLINE_REMAINING_UNSAFE'
    p = np.asarray(position, dtype=float)[:2]
    ref = np.asarray(p_ref, dtype=float)[:2]
    if (not np.all(np.isfinite(np.r_[p, ref]))
            or not bounds[0] <= ref[0] <= bounds[2]
            or not bounds[1] <= ref[1] <= bounds[3]
            or float(np.max(np.abs(ref))) >= float(fence) - 0.3):
        return False, 'REF_OUT_OF_BOUNDS'
    if not obs_grid.line(p, ref):
        return False, 'LIVE_LINE_UNSAFE'
    if not physical_braking_line_allowed(obs_grid, p, measured_v, max_acc, bounds, fence, reaction_s=reaction_s):
        return False, 'TANGENTIAL_BRAKING_LINE_UNSAFE'
    return True, 'OK'


def eval_search_blockers(cfg, camera, axes_ready, pure_exploration, worker_warm,
                         *, now_wall=None, trial_blockers_fn=None):
    """Fix-6 & Fix-8: Compute search readiness blockers with pure-exploration support."""
    blockers = []
    if not worker_warm:
        blockers.append('SIL 规划进程池尚未完成地面预热')
    if pure_exploration:
        # Pure exploration mode bypasses ONLY ET10 recognition model & downward axes checks.
        # FCU / VINS / EGO map / battery / RC checks live in Navigator.readiness_blockers().
        return blockers
    now_w = time.time() if now_wall is None else float(now_wall)
    cam = camera or {}
    search_cfg = cfg.get('search', {})
    if search_cfg.get('target_control') != 'image_servo':
        blockers.append('实验二需使用图像居中控制配置')
    if not 0.0 <= now_w - float(cam.get('updated_wall', 0.0)) < 1.5:
        blockers.append('双相机服务状态过期')
    if cam.get('target_control') != 'image_servo':
        blockers.append('等待相机服务切换图像居中模式')
    if not cam.get('model_ready'):
        blockers.append(cam.get('model_reason') or 'ET10 检测模型未就绪')
    elif not cam.get('flight_model_ready') and search_cfg.get('operation_mode') != 'supervised_trial':
        blockers.append('ET10 模型尚未通过完整实飞识别验收')
    for name in ('front', 'down'):
        if not cam.get('cameras', {}).get(name, {}).get('live'):
            blockers.append(name + ' 相机图像未就绪')
    if not axes_ready:
        blockers.append('下视画面与机体方向尚未核对（无需内参标定）')
    if search_cfg.get('operation_mode') == 'supervised_trial' and trial_blockers_fn is not None:
        blockers.extend(trial_blockers_fn(cfg, cam))
    elif search_cfg.get('operation_mode') != 'supervised_trial' and search_cfg.get('flight_commissioned') is not True:
        blockers.append('图像搜寻尚未完成飞行验收，当前为地面部署模式')
    return blockers


def trajectory_yaw_reference(traj, elapsed, measured, previous, delta_s, pose_age, rate_limit=0.65):
    """Sample the shared clock, then apply the existing execution heading guard."""
    from search_heading import heading_reference
    curve = getattr(traj, 'yaw_trajectory', None)
    if curve is not None:
        wanted, rate, acceleration = curve.sample(elapsed)
    else:
        velocity = traj.sample(elapsed)[1][:2]
        if np.linalg.norm(velocity) > 0.035:
            wanted = math.atan2(velocity[1], velocity[0])
        elif getattr(traj, 'target_yaw', None) is not None:
            wanted = float(traj.target_yaw)
        else:
            wanted = previous
        rate = acceleration = 0.0
    command = heading_reference(measured, wanted, previous, delta_s, pose_age, rate=rate_limit, lead=0.35)
    limited = curve is not None and abs(wrap(command - wanted)) > 0.005
    return command, (0.0 if limited else rate), (0.0 if limited else acceleration), limited


class PublishJitterTracker:
    """Tracks 50 Hz setpoint publish interval p99/max for Phase 3 NX gate."""

    def __init__(self, maxlen=250):
        self._last = None
        self._samples_ms = deque(maxlen=maxlen)

    def mark(self, now_mono=None):
        t = time.monotonic() if now_mono is None else float(now_mono)
        if self._last is not None:
            dt_ms = (t - self._last) * 1000.0
            if 0.0 <= dt_ms < 5000.0:
                self._samples_ms.append(dt_ms)
        self._last = t

    def reset(self):
        self._last = None

    def summary(self):
        if not self._samples_ms:
            return {'n': 0, 'p95_ms': None, 'p99_ms': None, 'max_ms': None}
        arr = np.asarray(self._samples_ms, dtype=float)
        return {
            'n': len(arr),
            'p95_ms': round(float(np.percentile(arr, 95)), 2),
            'p99_ms': round(float(np.percentile(arr, 99)), 2),
            'max_ms': round(float(np.max(arr)), 2),
        }


# ---------------------------------------------------------------------------
# Live ROS 2 Node (only instantiated when rclpy + real-flight Navigator exist)
# ---------------------------------------------------------------------------

def _build_ros_navigator_class():
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from std_msgs.msg import String
    from mavros_msgs.msg import StatusText
    from nav_node import Navigator
    from core import ROOT, inflation_details
    from field_grid import ObservedGrid
    from ground_views import GroundViews
    from near_depth_obstacles import NearObstacles
    from depth_receipt import accept_depth_receipt
    from search_io import SearchIO
    from search_area import area_region, validate_bounds, load_saved_area
    from search_trial import trial_blockers
    from front_candidate_review import FrontCandidateReview
    from front_target import stable_hint, hint_evidence, remembered_hint
    from target_memory import TargetMemory
    from down_recheck import DownRecheck
    from flight_transition import TakeoffSettle, HoverHeightReference, fcu_exit
    from takeoff_feedback import TakeoffFeedback
    from search_outcome import SearchOutcome
    from ground_restart import request_restart, read as read_restart, STATUS as RESTART_STATUS
    from session_monitor import state_payload, process_snapshot
    from visual_servo import (
        settings as servo_settings,
        axes,
        axes_from_observations,
        ImageTrack,
        CenterDwell,
        PlanarReference,
        corridor_allowed,
        load_axes_record,
        damped_image_velocity,
        down_velocity,
    )
    from search_heading import heading_reference

    class SilRealFlightNavigator(Navigator):
        allowed_actions = [a for a in Navigator.allowed_actions if a not in ('navigate', 'set_goal')] + [
            'explore', 'capture_start', 'capture_stop', 'confirm_visual_axes',
            'set_search_bounds', 'restart_ground', 'set_sil_planner', 'set_pure_exploration', 'set_codex_options',
        ]

        def __init__(self):
            self.process_started_wall = time.time()
            self.ever_armed = False
            self.flight_requested = False
            self.obs_grid = None
            self.sil_grid = None
            self.camera = {}
            self.search_active = False
            self.search_state = 'GROUND'
            self.search_reason = 'SIL 连续交接实飞模式；等待定位、地图与地面预热'
            self.search_started = 0.0
            self.search_elapsed = 0.0
            self.search_yaw_ref = 0.0
            self.search_yaw_rate = 0.0
            self.search_yaw_acc = 0.0
            self.yaw_reference_limited = False
            self.search_yaw_time = 0.0
            self.last_corridor_check_t = -1e9
            self.scan_state = None
            self.bootstrap_done = False

            self.visual_owner = None
            self.visual_reference = None
            self.visual_started = 0.0
            self.front_metric_hint = None
            self.front_metric_token = 0
            self.front_metric_hint_wall = 0.0
            self.near_window_s = 1.5
            self.last_visit_pos = None
            self.last_known_progress_wall = None
            self.last_known_progress_pct = 0.0
            self.found_record = None
            self.tilt = math.inf
            self.target_memory = TargetMemory()
            self.near_obstacles = NearObstacles()
            self.ground_views = GroundViews()
            self.view_poses = deque(maxlen=250)
            self.takeoff_settle = TakeoffSettle()
            self.search_start_pending = False
            self.settle_height_reference = None
            self.fcu_messages = deque(maxlen=30)
            self.fcu_control_exit = None
            self.takeoff_feedback = TakeoffFeedback()
            self.takeoff_request_id = None
            self.publish_jitter = PublishJitterTracker()

            super().__init__()
            self.ground_check.seconds = self.c['safety']['stable_seconds']
            self.outcome = SearchOutcome(self.journal, self.c['runtime']['nx_ip'])
            self.search_io = SearchIO(self.journal)

            self.pure_exploration = bool(self.c['search'].get('pure_exploration_mode', False))
            self.sil_cfg = dict(self.c['search'].get('sil_planner', {}))
            self.sil_planner = SilHandoverPlanner(
                self.sil_cfg,
                use_process_pool=True,
                on_fallback=lambda payload: self.event('sil_handover_fallback', **payload),
                on_no_window=lambda info: self.event('sil_handover_no_window', **info),
            )

            self.c['search']['bounds_m'] = load_saved_area(
                self.journal / 'search_area.json',
                self.region_base | {'search': self.c['search'], 'runtime': self.c['runtime']},
            )
            self._apply_area_region(self.c['search']['bounds_m'])
            self._rebuild_sil_grid()

            self.servo = servo_settings(self.c['search'])
            self.front_candidate_review = FrontCandidateReview()
            self.axes_record = load_axes_record(self.journal, ROOT / '程序文件', self.c['runtime']['nx_ip'])
            self._reset_image_tracks()

            self.create_subscription(StatusText, '/mavros/statustext/recv', self.on_fcu_text, qos_profile_sensor_data)
            self.create_subscription(String, '/nav/depth_acquisition', self.on_depth_acquisition, 1)

            # Fix-8: Ground warmup of spawn worker pool at startup.
            try:
                self.sil_planner.warmup(timeout_s=15.0)
                self.event('sil_worker_warmed', worker_pid=self.sil_planner.worker_pid)
            except Exception as exc:
                self.event('sil_worker_warmup_failed', error=str(exc))

            self.create_timer(0.2, self.search_tick)

        def create_subscription(self, msg_type, topic, callback, qos_profile, **kwargs):
            reliable = ('/nav/odom', '/nav/sensor_status', '/nav/depth_acquisition')
            best_effort = ('/mavros/local_position/pose', '/nav/navigation_view')
            if topic in reliable + best_effort:
                qos_profile = QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.RELIABLE if topic in reliable else ReliabilityPolicy.BEST_EFFORT,
                )
            return super().create_subscription(msg_type, topic, callback, qos_profile, **kwargs)

        def _apply_area_region(self, bounds, region=None):
            region = area_region(self.region_base, bounds) if region is None else region
            self.region = region
            self.region_error = None
            self.f['fence'] = region['fence']
            self.c['map']['size'] = list(region['map_size'])
            self.safe.fence = self.f['fence']
            self.height_revision = uuid.uuid4().hex
            self.height_ready = False
            self.planner_status = {}
            self.planner_time = 0.0
            self.obs_grid = None
            self.publish_height()

        def _rebuild_sil_grid(self):
            body = float(self.c['commissioning'].get('body_radius_measured_m')
                         or self.c['commissioning'].get('body_radius_configured_m') or 0.20)
            grid_settings = {
                **self.sil_cfg,
                'resolution': float(self.c['map']['resolution']),
                'max_vel': float(self.f['max_vel']),
                'bounds_m': list(self.c['search']['bounds_m']),
                'pure_exploration_mode': self.pure_exploration,
            }
            self.sil_grid = RealFlightSilGrid(grid_settings, height=self.f['height'], body_radius=body)

        def _reset_image_tracks(self):
            self.down_recheck = DownRecheck()
            self.down_track = ImageTrack('down', self.servo)
            self.front_track = ImageTrack('front', self.servo)
            self.front_review_track = ImageTrack('front', self.servo)
            self.front_candidate_review.active = None
            self.dwell = CenterDwell()
            self.found_record = None
            self.front_metric_hint = None
            self.front_metric_hint_wall = 0.0

        def _active_target_hint(self, now_mono=None):
            nm = time.monotonic() if now_mono is None else float(now_mono)
            ttl_s = float(self.sil_cfg.get('front_hint_ttl_s', 2.0))
            return resolve_active_target_hint(
                self.front_metric_hint,
                self.front_metric_hint_wall,
                self.front_metric_token,
                nm,
                pure_exploration=self.pure_exploration,
                ttl_s=ttl_s,
            )

        def on_odom(self, m):
            previous = self.times.get('odom', 0.0)
            super().on_odom(m)
            if self.times.get('odom', 0.0) <= previous:
                return
            q = m.pose.pose.orientation
            norm = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w
            if abs(norm - 1.0) < 0.02:
                self.tilt = math.acos(float(np.clip(1.0 - 2.0*(q.x*q.x + q.y*q.y)/norm, -1.0, 1.0)))

        def http_resource(self, requested):
            from urllib.parse import urlsplit, parse_qs
            path = urlsplit(requested).path
            if path == '/api/operator-heartbeat':
                self.last_ground = time.monotonic()
                return json.dumps({'received': True, 'generation': self.generation}).encode(), 'application/json'
            if path == '/api/state':
                self.last_ground = time.monotonic()
                return json.dumps(self.snapshot, ensure_ascii=False).encode(), 'application/json'
            if path == '/api/search' and hasattr(self, 'search_io'):
                return self.search_io.body, 'application/json'
            if path in ('/api/camera/front', '/api/camera/down'):
                from camera_preview import request_preview
                query = parse_qs(urlsplit(requested).query)
                try:
                    after = float(query.get('after', ['nan'])[0])
                except (TypeError, ValueError):
                    after = None
                packet = request_preview(self.journal, path.rsplit('/', 1)[1], query.get('fps', [2])[0], after)
                return json.dumps(packet).encode(), 'application/json'
            assets = {'/': 'web.html', '/index.html': 'web.html', '/nav.js': 'nav.js',
                      '/nav.css': 'nav.css', '/web_overlay.js': 'web_overlay.js',
                      '/camera_preview.js': 'camera_preview.js', '/operator_link.js': 'operator_link.js',
                      '/web_freshness.js': 'web_freshness.js'}
            if path in assets:
                name = assets[path]
                mime = 'text/css' if name.endswith('.css') else 'text/javascript' if name.endswith('.js') else 'text/html'
                try:
                    return (ROOT/'程序文件'/name).read_bytes(), mime + '; charset=utf-8'
                except OSError:
                    return b'', mime
            return None

        def on_depth_acquisition(self, m):
            try:
                packet = json.loads(m.data)
                result = accept_depth_receipt(
                    packet, self.recovery_id, self.origin_reset_stamp,
                    self.times['depth'], self.now(), self.c['source']['max_stamp_age'],
                )
            except (ValueError, TypeError, AttributeError):
                return
            if result is not None:
                self.times['depth'], self.depth_count = result
                self.near_obstacles.observe(packet, self.now(), self.recovery_id)

        def on_navigation_view(self, m):
            super().on_navigation_view(m)
            try:
                if not self.height_ready or len(m.data) > 256000:
                    return
                view = json.loads(m.data)
                if view.get('stamp', 0) <= self.origin_reset_stamp:
                    return
                obs = ObservedGrid(
                    view, self.height_revision, self.f['height'],
                    inflation_details(self.c)['effective_m'], self.now(),
                )
                self.obs_grid = obs
                if self.sil_grid is None:
                    self._rebuild_sil_grid()
                self.sil_grid.sync_from_observed_grid(obs)
                self.sil_grid.sync_cover_from_ground_views(self.ground_views.covered)
            except (ValueError, TypeError, KeyError):
                return

        def grid_live(self):
            return (
                self.obs_grid is not None
                and self.sil_grid is not None
                and self.obs_grid.revision == self.height_revision
                and 0.0 <= self.now() - self.obs_grid.stamp <= float(self.c['search']['map_timeout_s'])
            )

        def axes_ready(self):
            r = self.axes_record
            info = self.camera.get('cameras', {}).get('down', {})
            ready = (
                r.get('confirmed') is True
                and r.get('aircraft_ip') == self.c['runtime']['nx_ip']
                and r.get('device_identity') is not None
                and r.get('device_identity') == self.camera.get('down_device_identity')
                and r.get('image_size') == info.get('image_size')
            )
            self.servo['direction_verified'] = False
            if ready:
                try:
                    self.servo['image_to_body_flu'] = r['image_to_body_flu']
                    axes(self.servo)
                    self.servo['direction_verified'] = True
                except (ValueError, TypeError, KeyError):
                    pass
            return self.servo['direction_verified']

        def search_blockers(self):
            return eval_search_blockers(
                self.c, self.camera, self.axes_ready(),
                self.pure_exploration, self.sil_planner.worker_warm,
                trial_blockers_fn=trial_blockers,
            )

        def readiness_blockers(self):
            return super().readiness_blockers() + self.search_blockers()

        def on_fcu_text(self, m):
            text = str(m.text).strip('\0 \n\r')[:240]
            if not text:
                return
            row = dict(stamp=self.now(), severity=int(m.severity), text=text)
            self.fcu_messages.append(row)
            self.takeoff_feedback.fcu_text(row['stamp'], row['severity'], text)
            self.event('fcu_status_text', **row)

        def on_state(self, m):
            if m.armed:
                self.ever_armed = True
            previous = self.state
            context = fcu_exit(
                previous.mode, previous.armed, m.mode, m.armed, self.phase, self.now(),
                getattr(self, 'external_status', {}),
                time.monotonic() - getattr(self, 'external_time', 0.0),
                self.fcu_messages,
            )
            super().on_state(m)
            if context is not None:
                self.fcu_control_exit = context
                self.event('fcu_control_exit', **context)

        def _require_ground_disarmed(self, label):
            if (self.state.armed or not self.state.connected
                    or not 0.0 <= self.now() - self.times['fcu'] < 1.0
                    or self.phase not in ('READY', 'LANDED')):
                raise ValueError(f'{label}仅可在飞控在线、地面未解锁时修改')

        def action(self, m):
            act = m.get('action')
            if act == 'takeoff':
                self.flight_requested = True
            if act == 'set_codex_options':
                self._require_ground_disarmed('航向模式')
                updates = {}
                for key in ('local_view_refinement', 'yaw_planner'):
                    if key in m:
                        enabled = m.get(key)
                        if type(enabled) is not bool:
                            raise ValueError(key + ' 必须为布尔值')
                        updates[key] = enabled
                if not updates:
                    raise ValueError('至少需指定一项开关参数')
                for key, enabled in updates.items():
                    self.sil_cfg.setdefault(key, {})['enabled'] = enabled
                    self.sil_planner.cfg.setdefault(key, {})['enabled'] = enabled
                self.sil_planner.clear_motion('CODEX_OPTIONS_CHANGED')
                self._rebuild_sil_grid()
                self.event('codex_options_changed', **updates)
                if 'yaw_planner' in updates:
                    self.reason = '航向模式已切换为：偏航转头（观测视点）' if updates['yaw_planner'] else '航向模式已切换为：跟随航线方向'
                return
            if act == 'set_pure_exploration':
                self._require_ground_disarmed('纯探索首飞开关')
                enabled = m.get('enabled')
                if type(enabled) is not bool:
                    raise ValueError('enabled 必须为布尔值')
                self.pure_exploration = enabled
                self.c['search']['pure_exploration_mode'] = enabled
                if self.sil_grid is not None:
                    self.sil_grid.set_pure_exploration(enabled)
                self.sil_planner.clear_motion('PURE_EXPLORATION_SWITCH')
                self.event('pure_exploration_mode', enabled=enabled)
                self.reason = '已切换纯探索首飞模式（仅跳过识别模型检查，全部安全门禁保留）' if enabled else '已恢复完整 ET10 双相机搜寻模式'
                return
            if act == 'set_sil_planner':
                self._require_ground_disarmed('SIL 规划模式与轨迹后端')
                mode = m.get('planning_mode')
                ttype = m.get('trajectory_type')
                handover = m.get('handover')
                no_dir = m.get('no_directed_scan')
                self.sil_planner.set_mode(
                    planning_mode=mode, trajectory_type=ttype,
                    handover=handover, no_directed_scan=no_dir,
                )
                self.sil_cfg.update(
                    planning_mode=self.sil_planner.planning_mode,
                    trajectory_type=self.sil_planner.trajectory_type,
                    continuous_handover=self.sil_planner.handover_enabled,
                    no_directed_scan=self.sil_planner.no_directed_scan,
                )
                self.event('sil_planner_mode', **self.sil_cfg)
                self.reason = f'SIL 规划已设为 {self.sil_planner.planning_mode}/{self.sil_planner.trajectory_type}'
                return
            if act == 'set_search_bounds':
                self._require_ground_disarmed('探索范围')
                bounds = validate_bounds(m.get('bounds_m'), self.region_base)
                self.c['search']['bounds_m'] = bounds
                self._apply_area_region(bounds)
                self._rebuild_sil_grid()
                self.sil_planner.clear_motion('BOUNDS_CHANGED')
                self.ground_views = GroundViews()
                self.event('search_bounds_edited', bounds_m=bounds)
                return
            if act == 'confirm_visual_axes':
                self._require_ground_disarmed('下视方向核对')
                if (not 0.0 <= time.time() - self.camera.get('updated_wall', 0.0) < 1.0
                        or not self.camera.get('cameras', {}).get('down', {}).get('live')
                        or not self.camera.get('down_device_identity')):
                    raise ValueError('须有当前下视图像及 USB 设备身份')
                matrix = axes_from_observations(m.get('nose_image_direction'), m.get('left_image_direction'))
                record = dict(
                    confirmed=True, aircraft_ip=self.c['runtime']['nx_ip'],
                    device_identity=self.camera['down_device_identity'],
                    image_size=self.camera['cameras']['down']['image_size'],
                    image_to_body_flu=matrix,
                    nose_image_direction=m['nose_image_direction'],
                    left_image_direction=m['left_image_direction'],
                    updated_wall=time.time(),
                    source='operator_observed_object_motion_with_aircraft_stationary',
                )
                p = self.journal / 'visual_axes.json'
                tmp = p.with_suffix('.tmp')
                tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
                tmp.replace(p)
                self.axes_record = record
                self.axes_ready()
                self.event('visual_axes_confirmed', **record)
                return
            if act == 'explore':
                if self.search_active:
                    return
                blockers = self.search_blockers()
                if blockers:
                    raise ValueError('；'.join(blockers))
                if not self.readiness() or self.phase != 'HOVER' or not self.grid_live():
                    raise ValueError('须起飞悬停并取得当前参数版本的已知自由地图')
                self._reset_image_tracks()
                self.sil_planner.clear_motion('SEARCH_START')
                self.visual_owner = None
                self.visual_reference = None
                self.search_active = True
                self.search_state = 'EXPLORING'
                self.search_started = self.now()
                self.search_elapsed = 0.0
                self.search_yaw_ref = self.yaw
                self.search_yaw_rate = self.search_yaw_acc = 0.0
                self.yaw_reference_limited = False
                self.search_yaw_time = self.now()
                self.bootstrap_done = False
                self.scan_state = None
                self.last_visit_pos = None
                self.last_known_progress_wall = None
                self.last_known_progress_pct = 0.0
                self.takeoff_settle = TakeoffSettle()
                self.search_start_pending = True
                self.settle_height_reference = None
                self.event('search_started', pure_exploration=self.pure_exploration,
                           planning_mode=self.sil_planner.planning_mode,
                           trajectory_type=self.sil_planner.trajectory_type,
                           handover=self.sil_planner.handover_enabled)
                return
            if act in ('stop', 'land', 'localize', 'confirm', 'prepare_origin', 'set_parameters', 'set_height'):
                self.search_active = False
                self.visual_owner = None
                self.visual_reference = None
                self.sil_planner.clear_motion('ACTION_' + str(act).upper())
                if act in ('localize', 'confirm', 'prepare_origin', 'set_parameters', 'set_height'):
                    self.obs_grid = None
                    self._rebuild_sil_grid()
                if act in ('localize', 'confirm', 'prepare_origin'):
                    self.ground_views = GroundViews()
                    self.view_poses.clear()
                self.search_state = 'PAUSED'
                self._reset_image_tracks()
            if act == 'takeoff':
                blockers = self.search_blockers()
                if blockers:
                    raise ValueError('；'.join(blockers))
                self._reset_image_tracks()
                self.fcu_control_exit = None
                self.takeoff_request_id = m.get('request_id')
            super().action(m)

        def stop(self, reason):
            self.search_active = False
            self.visual_owner = None
            self.visual_reference = None
            self.sil_planner.clear_motion(str(reason))
            self.search_yaw_rate = self.search_yaw_acc = 0.0
            self.yaw_reference_limited = False
            super().stop(reason)

        def output(self, p, v, a, y):
            # Fix-7: Strict ownership boundary. TAKEOFF/BRAKING/LANDING/TAKEN_OVER pass straight through.
            if not should_take_output_ownership(self.phase, self.search_active):
                self.publish_jitter.mark()
                super().output(p, v, a, y)
                return

            now = self.now()
            # Fix-7: Explicit depth & map freshness watchdog in HOVER exploration state.
            if (not self.grid_live()
                    or any(not 0.0 <= now - self.times[k] < self.f['depth_timeout'] for k in ('depth', 'map'))):
                self.event('sil_rf_input_lost', reason='DEPTH_OR_MAP_LOST')
                self.stop('DEPTH_OR_MAP_LOST')
                return

            # Smooth hover height restore before launching exploration trajectory.
            if self.search_start_pending:
                if abs(self.p[2] - self.f['height']) <= 0.15:
                    if self.settle_height_reference is None:
                        self.settle_height_reference = HoverHeightReference(float(p[2]), self.f['height'], now)
                    z, vz, az = self.settle_height_reference.sample(now)
                    p = np.array([float(p[0]), float(p[1]), z], dtype=float)
                    v = np.array([0.0, 0.0, vz], dtype=float)
                    a = np.array([0.0, 0.0, az], dtype=float)
                    self.hold = p.copy()
                self.publish_jitter.mark()
                super().output(p, v, a, self.search_yaw_ref)
                return

            p_cmd = np.asarray(p, dtype=float).copy()
            v_cmd = np.zeros(3, dtype=float)
            a_cmd = np.zeros(3, dtype=float)
            y_cmd = self.search_yaw_ref

            # Branch 1: Downward 2D visual servoing (real-flight visual_servo.py + corridor_allowed)
            if not self.pure_exploration and self.visual_owner == 'down':
                if not self.axes_ready() or not 0.0 <= time.time() - self.camera.get('updated_wall', 0.0) < 1.5:
                    self.stop('IMAGE_CONTROL_INPUT_LOST')
                    return
                if self.visual_reference is None:
                    self.visual_reference = PlanarReference(self.p, now - 0.02)
                try:
                    body_wanted = down_velocity(self.down_track, self.servo, time.time(), self.tilt)
                    cy, sy = math.cos(self.yaw), math.sin(self.yaw)
                    wanted_world = np.array([[cy, -sy], [sy, cy]]) @ body_wanted
                    wanted = damped_image_velocity(wanted_world, self.v, min(self.f['max_vel'], self.servo['max_speed_m_s']))
                    xy, vel2, acc2 = self.visual_reference.step(
                        self.p, wanted, now,
                        min(self.f['max_vel'], self.servo['max_speed_m_s']),
                        min(self.f['max_acc'], self.servo['max_acc_m_s2']),
                        self.servo['max_reference_lead_m'],
                    )
                    if not corridor_allowed(
                        self.obs_grid, self.p, xy, vel2, self.v,
                        min(self.f['max_acc'], self.servo['max_acc_m_s2']),
                        self.c['search']['bounds_m'], self.safe.fence,
                    ):
                        raise ValueError('视觉移动或刹停走廊存在障碍/未知区域')
                    p_cmd = np.array([xy[0], xy[1], self.f['height']], dtype=float)
                    v_cmd = np.array([vel2[0], vel2[1], 0.0], dtype=float)
                    a_cmd = np.array([acc2[0], acc2[1], 0.0], dtype=float)
                    self.hold = p_cmd.copy()
                except ValueError as exc:
                    self.stop('IMAGE_CONTROL_BLOCKED: ' + str(exc))
                    return

            # Branch 2: SIL Iter 01-05 B-spline / Bezier trajectory & C2 continuous handover
            elif self.sil_planner.trajectory is not None:
                target_hint, target_token = self._active_target_hint()
                committed = self.sil_planner.try_commit_handover(
                    now, self.sil_grid, self.p, self.yaw, self.f['max_vel'],
                    target_hint=target_hint,
                    target_token=target_token,
                    inputs_healthy=True,
                    speed_scale=1.0,
                    yaw_tracking_healthy=not self.yaw_reference_limited,
                )
                if committed is not None:
                    self.event('sil_handover_committed', **committed)

                traj = self.sil_planner.trajectory
                elapsed = self.sil_planner.logical_elapsed(now)
                p_ref, v_ref, a_ref = traj.sample(min(elapsed, traj.duration))
                p_cmd = np.array([float(p_ref[0]), float(p_ref[1]), float(self.f['height'])], dtype=float)
                v_cmd = np.array([float(v_ref[0]), float(v_ref[1]), 0.0], dtype=float)
                a_cmd = np.array([float(a_ref[0]), float(a_ref[1]), 0.0], dtype=float)
                self.hold = p_cmd.copy()

                # Defense 2 (Fix-3 & Fix-9 + Tiered far-shrink detour; NEVER soften near/braking stops)
                if now - self.last_corridor_check_t >= 0.08 or float(np.linalg.norm(v_cmd[:2])) > 0.08:
                    self.last_corridor_check_t = now
                    p95_ms = (
                        float(np.percentile(list(self.sil_planner.plan_ms_history), 95))
                        if self.sil_planner.plan_ms_history else 250.0
                    )
                    map_age_s = max(0.0, now - float(self.obs_grid.stamp)) if self.obs_grid is not None else 0.25
                    near_win_s = compute_near_safety_window_s(
                        self.v, self.f['max_acc'],
                        reaction_s=float(self.sil_cfg.get('braking_reaction_s', 0.10)),
                        map_age_s=map_age_s,
                        plan_p95_ms=p95_ms,
                    )
                    self.near_window_s = near_win_s
                    hard_safe, corr_reason, far_shrink = bspline_cruise_corridor_status(
                        self.obs_grid, self.sil_grid, traj, elapsed, self.p, p_cmd, self.v,
                        self.f['max_acc'], self.c['search']['bounds_m'], self.safe.fence,
                        reaction_s=float(self.sil_cfg.get('braking_reaction_s', 0.10)),
                        near_window_s=near_win_s,
                    )
                    if not hard_safe:
                        self.event('sil_corridor_brake', reason=corr_reason, position=self.p.tolist())
                        self.stop('SEARCH_CORRIDOR_UNSAFE: ' + corr_reason)
                        return
                    if far_shrink:
                        self.sil_planner.corridor_detour_stats['far_shrink_seen'] += 1
                        if self.sil_planner.preplan_enabled and self.sil_planner.request_corridor_detour(now, self.sil_grid.version):
                            self.event(
                                'sil_corridor_detour_requested',
                                map_version=int(self.sil_grid.version),
                                near_window_s=round(near_win_s, 2),
                            )
                            near_pts = self.near_obstacles.points(now, self.recovery_id)
                            near_inf = inflation_details(self.c)['effective_m'] + 0.035
                            self.sil_planner.maybe_submit_corridor_detour(
                                now, self.sil_grid, self.p, self.yaw,
                                self.f['height'], self.f['max_vel'], self.f['max_acc'],
                                near_window_s=near_win_s,
                                target_hint=target_hint,
                                target_token=target_token,
                                near_obstacles=near_pts,
                                near_inflation_m=near_inf,
                            )

                # Defense 3: Tracking error & actual speed guard
                max_terr = float(self.sil_cfg.get('max_track_error_m', 0.25))
                if float(np.linalg.norm(p_cmd[:2] - self.p[:2])) > max_terr:
                    self.stop('SEARCH_TRACK_ERROR')
                    return
                if float(np.linalg.norm(self.v[:2])) > max(1.5 * self.f['max_vel'], self.f['max_vel'] + 0.08):
                    self.stop('SEARCH_ACTUAL_SPEED_HIGH')
                    return

                # Position and scalar yaw B-splines share one logical clock.
                dt_y = max(0.0, min(0.05, now - self.search_yaw_time))
                pose_age = now - self.times.get('odom', 0.0)
                yaw_limit = float(self.sil_cfg.get('yaw_planner', {}).get('max_rate_rad_s', 0.65))
                y_cmd, self.search_yaw_rate, self.search_yaw_acc, self.yaw_reference_limited = trajectory_yaw_reference(
                    traj, elapsed, self.yaw, self.search_yaw_ref, dt_y, pose_age, yaw_limit)
                self.search_yaw_ref = y_cmd
                self.search_yaw_time = now

                if elapsed >= traj.duration and float(np.linalg.norm(self.p[:2] - traj.end[:2])) <= self.f['arrival_distance']:
                    self.sil_grid.visit(self.p, yaw=self.yaw)
                    self.sil_planner.trajectory = None
                    self.sil_planner.trajectory_id = None

            # Defense 1: Instantaneous 10 Hz near-depth obstacle check
            obstacle = self.near_obstacles.check(
                now, self.recovery_id, self.p, p_cmd, v_cmd, self.v,
                self.f['max_acc'], inflation_details(self.c)['effective_m'],
            )
            if obstacle.get('blocked'):
                self.event('search_current_depth_brake', **obstacle, position=self.p.tolist())
                self.stop('SEARCH_MOVING_OBSTACLE')
                return

            self.publish_jitter.mark()
            super().output(p_cmd, v_cmd, a_cmd, y_cmd)

        def search_tick(self):
            self.camera = self.search_io.camera
            if not self.search_active or self.phase != 'HOVER' or not self.grid_live():
                return
            now = self.now()
            self.search_elapsed = max(0.0, now - self.search_started)

            if self.search_start_pending:
                if abs(self.p[2] - self.f['height']) <= 0.08 and float(np.linalg.norm(self.v)) < 0.08:
                    self.search_start_pending = False
                    self.settle_height_reference = None
                return

            # Update ground coverage from real exposures (neutralized in pure_exploration mode)
            if not self.pure_exploration and self.axes_ready():
                self.view_poses.append((time.time(), self.p.copy(), 0.0, float(np.linalg.norm(self.v)), self.yaw))
                self.ground_views.observe(
                    self.camera, self.view_poses, time.time(),
                    self.f['height'], self.f['max_vel'],
                    grid=self.obs_grid, image_axes=axes(self.servo),
                )
                self.sil_grid.sync_cover_from_ground_views(self.ground_views.covered)

            # Target detection & visual servo handoff (disabled in pure_exploration mode)
            if not self.pure_exploration:
                now_wall = time.time()
                self.down_track.update(self.camera, now_wall)
                self.front_track.update(self.camera, now_wall)
                if self.down_track.acquirable(now_wall) or (self.visual_owner == 'down' and self.down_track.live(now_wall)):
                    if self.visual_owner != 'down':
                        self.sil_planner.clear_motion('DOWN_VISUAL_CAPTURE')
                        self.visual_owner = 'down'
                        self.visual_reference = None
                        self.visual_started = now
                        self.search_state = 'DOWN_SERVO'
                        self.event('down_visual_servo_engaged')
                    if self.dwell.update(
                        self.down_track, now_wall, float(np.linalg.norm(self.v)),
                        float(self.p[2] - self.f['height']), self.tilt,
                        self.c['search'].get('hover_dwell_s', 2.0),
                    ):
                        self.search_state = 'SUCCESS'
                        self.search_active = False
                        self.visual_owner = None
                        self.found_record = {'stamp': now, 'position': self.p.tolist()}
                        self.event('search_success', position=self.p.tolist(), elapsed_s=self.search_elapsed)
                    return

                if self.visual_owner == 'down':
                    self.dwell.reset('target_stale')
                    if self.down_track.last is not None and now_wall - self.down_track.last['stamp'] < self.servo['lost_wait_s']:
                        return
                    self.visual_owner = None
                    self.visual_reference = None
                    self.search_yaw_ref = self.yaw
                    self.search_yaw_rate = self.search_yaw_acc = 0.0
                    self.yaw_reference_limited = False
                    self.search_state = 'EXPLORING'
                if self.front_track.live(now_wall):
                    hint = stable_hint(self.front_track, now_wall, self.recovery_id)
                    if hint is not None and hint.get('point') is not None:
                        now_mono = time.monotonic()
                        ttl_s = float(self.sil_cfg.get('front_hint_ttl_s', 2.0))
                        expired = (self.front_metric_hint is None) or (now_mono - self.front_metric_hint_wall > ttl_s)
                        shifted = (
                            not expired
                            and float(np.linalg.norm(
                                np.asarray(hint['point'])[:2] - np.asarray(self.front_metric_hint['point'])[:2]
                            )) > 0.15
                        )
                        if expired or shifted:
                            self.front_metric_token += 1
                        self.front_metric_hint = hint
                        self.front_metric_hint_wall = now_mono

            target_hint, target_token = self._active_target_hint()

            if self.last_visit_pos is None or float(np.linalg.norm(self.p[:2] - self.last_visit_pos)) >= 0.40:
                self.sil_grid.visit(self.p, yaw=self.yaw)
                self.last_visit_pos = self.p[:2].copy()

            now_mono = time.monotonic()
            known_pct_now = 100.0 * float((self.sil_grid.g != -1).sum()) / max(1, self.sil_grid.g.size)
            if self.last_known_progress_wall is None or known_pct_now >= self.last_known_progress_pct + 0.25:
                self.last_known_progress_pct = known_pct_now
                self.last_known_progress_wall = now_mono
            if (
                (self.pure_exploration or target_hint is None)
                and self.visual_owner is None
                and known_pct_now >= 98.5
                and self.last_known_progress_wall is not None
                and (now_mono - self.last_known_progress_wall) >= 8.0
                and (self.sil_planner.handover_stats.get('committed', 0) >= 1 or self.search_elapsed >= 15.0)
            ):
                stall_s = round(now_mono - self.last_known_progress_wall, 1)
                self.search_state = 'COMPLETE'
                self.search_reason = f'探索收敛完成 (known={known_pct_now:.2f}%, stall={stall_s}s)'
                self.event('exploration_complete', known_pct=round(known_pct_now, 2), stall_s=stall_s, elapsed_s=round(self.search_elapsed, 2))
                self.stop('EXPLORATION_COMPLETE')
                return

            # Poll async route planning result
            polled = self.sil_planner.poll_route_plan()
            if polled is not None and self.sil_planner.trajectory is None:
                res, _ = polled
                route = res.get('route') or []
                if route:
                    # Worker already fitted both curves; the ROS callback only binds the live map.
                    traj = hydrate_trajectory(res.get('traj_payload'), self.sil_grid)
                    tail = res.get('route_tail', [])
                    if traj is not None and (not traj.remaining_safe(0.0)
                            or np.linalg.norm(traj.sample(0.0)[0][:2] - self.p[:2]) > 0.14):
                        self.event('codex_start_discarded', reason='LIVE_MAP_OR_START_CHANGED')
                        traj = None
                    if traj is not None:
                        self.sil_planner.start_trajectory(traj, now, tail)
                        if res.get('target_approach'):
                            self.sil_grid.record_target_approach_entry(res['target_approach'])
                        self.search_state = 'APPROACH' if res.get('approach') else 'EXPLORING'
                        self.event(
                            'sil_traj_started',
                            traj_id=self.sil_planner.trajectory_id,
                            duration_s=round(float(traj.duration), 2),
                            route_len=len(route),
                            pts=getattr(traj, 'input_points_count', None),
                            consumed=getattr(traj, 'consumed', None),
                            tail=len(tail),
                            reason=res.get('reason'),
                        )

            near_pts = self.near_obstacles.points(now, self.recovery_id)
            near_inf = inflation_details(self.c)['effective_m'] + 0.035

            # Active trajectory -> attempt corridor detour first, then C2 continuous handover / Strategy-4 target preemption
            if self.sil_planner.trajectory is not None:
                self.sil_planner.maybe_submit_corridor_detour(
                    now, self.sil_grid, self.p, self.yaw,
                    self.f['height'], self.f['max_vel'], self.f['max_acc'],
                    near_window_s=self.near_window_s,
                    target_hint=target_hint,
                    target_token=target_token,
                    near_obstacles=near_pts, near_inflation_m=near_inf,
                )
                self.sil_planner.maybe_submit_handover(
                    now, self.sil_grid, self.p, self.yaw,
                    self.f['height'], self.f['max_vel'], self.f['max_acc'],
                    target_hint=target_hint,
                    target_token=target_token,
                    near_obstacles=near_pts, near_inflation_m=near_inf,
                )
                return

            # Idle in HOVER -> check Fix-11 start-edge escape before submitting new route plan
            start_pt = self.p[:2].copy()
            c0 = self.sil_grid.cell(start_pt)
            if not (self.sil_grid.inside(c0) and self.sil_grid.safe()[c0]):
                esc = self.sil_grid.nearest_safe(start_pt, max_dist=0.12, obs_grid=self.obs_grid)
                if esc is not None:
                    start_pt = esc
            self.sil_planner.submit_route_plan(
                self.sil_grid, start_pt, target_hint,
                near_obstacles=near_pts, near_inflation_m=near_inf,
                heading_hint=self.yaw,
                motion={'height': float(self.f['height']), 'max_vel': float(self.f['max_vel']),
                        'max_acc': float(self.f['max_acc']),
                        'yaw_state': [float(self.search_yaw_ref), float(self.search_yaw_rate), float(self.search_yaw_acc)]},
            )

        def report(self):
            super().report()
            eff_inf = inflation_details(self.c)['effective_m']
            self.snapshot['sil_handover'] = {
                'local_view_refinement': dict(self.sil_cfg.get('local_view_refinement', {})),
                'yaw_planner': dict(self.sil_cfg.get('yaw_planner', {})),
                'local_refinement_result': self.sil_planner.last_policy_status.get('local_refinement'),
                'yaw_reference_limited': self.yaw_reference_limited,
                'yaw_reference': [float(self.search_yaw_ref), float(self.search_yaw_rate), float(self.search_yaw_acc)],
                'yaw_target_fraction': (getattr(getattr(self.sil_planner.trajectory, 'yaw_trajectory', None), 'target_fraction', None)),
                'planning_mode': self.sil_planner.planning_mode,
                'trajectory_type': self.sil_planner.trajectory_type,
                'handover_enabled': self.sil_planner.handover_enabled,
                'no_directed_scan': self.sil_planner.no_directed_scan,
                'pure_exploration_mode': self.pure_exploration,
                'worker_warm': self.sil_planner.worker_warm,
                'worker_pid': self.sil_planner.worker_pid,
                'last_plan_ms': self.sil_planner.last_plan_ms,
                'handover_stats': self.sil_planner.handover_stats,
                'corridor_detours': dict(self.sil_planner.corridor_detour_stats),
                'obstacle_inflation_m': eff_inf,
                'unknown_envelope_m': self.sil_grid.eff_unknown_body if self.sil_grid else 0.20,
                'publish_jitter': self.publish_jitter.summary(),
            }
            self.snapshot['search'] = {
                'active': self.search_active,
                'state': self.search_state,
                'reason': self.search_reason,
                'elapsed_s': round(self.search_elapsed, 2),
                'pure_exploration_mode': self.pure_exploration,
                'found': self.found_record is not None,
            }

            grid = self.obs_grid
            camera = self.camera
            now_wall = time.time()
            data = dict(state=self.search_state, reason=self.search_reason, active=self.search_active,
                        localization_session=self.recovery_id, bounds_m=list(self.c['search']['bounds_m']),
                        area_map_ready=self.height_ready, blockers=self.search_blockers(), camera=camera,
                        operation_mode=self.c['search'].get('operation_mode', 'validated'),
                        grid=dict(rows=grid.rows, origin=grid.origin.tolist(), resolution=grid.r,
                                  stamp=grid.stamp, live=self.grid_live()) if grid else None,
                        candidate=self.front_metric_hint, evidence_frames=len(self.down_track.samples) if self.down_track.live(now_wall) else 0,
                        evidence_required=self.servo['min_frames'], hover_s=self.dwell.duration,
                        hover_required_s=self.c['search']['hover_dwell_s'], route=list(self.sil_planner.route),
                        updated_wall=now_wall, elapsed_s=self.search_elapsed, found=self.found_record,
                        visual_servo=dict(owner=self.visual_owner, direction_ready=self.servo['direction_verified']),
                        coverage_policy=dict(method='fuel_2d_standoff_atsp'), sil_handover=self.snapshot['sil_handover'])
            self.search_io.submit(data, grid, self.ground_views.points, len(self.ground_views.visited),
                                  self.ground_views.covered, self.ground_views.estimated_views)

        def destroy_node(self):
            self.sil_planner.shutdown()
            self.search_io.close()
            super().destroy_node()

    return SilRealFlightNavigator


def main():
    import rclpy
    cls = _build_ros_navigator_class()
    rclpy.init()
    node = cls()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
