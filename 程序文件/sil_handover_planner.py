"""Spawn-isolated SIL Iter 01-05 exploration & C2 continuous-handover planner.

Implements v1.2 contracts:
- Fix-2: ProcessPoolExecutor(max_workers=1, mp_context='spawn') isolates Python
  planning from the 50 Hz real-flight control thread (zero GIL contention on NX).
- Fix-8:
    * Zero threading.Event or Grid/SmoothTrajectory pickling across processes.
    * Workers return pure-numeric lightweight trajectory payloads; main process
      rehydrates SmoothTrajectory bound to the LIVE RealFlightSilGrid so
      remaining_safe() always certifies against the newest EGO map.
    * Explicit ground warmup() spawns and pre-imports the worker before takeoff.
- Full SIL Iter 01-05 preservation:
    * B-spline default + quintic Bezier switch, early fixed-start hull pruning,
      ESDF clearance push, soft_safe string-pull, FUEL time_lb yaw sync.
    * Dual-t_h deceleration handover retry, Root-Cause-1 pre-yaw suppression,
      early-preplan heading priority, speed-graded handover heading gates,
      Strategy-4 immediate target preemption, and low-speed .207 tier scaling.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import math
import multiprocessing
import os
import time
import cv2
import numpy as np

from sil_core_loader import PlanCancelled, SmoothTrajectory
from sil_exploration_policy import IncrementalFISCache
from sil_grid_adapter import RealFlightSilGrid
from sil_yaw_trajectory import YawTrajectory, build_yaw_trajectory, yaw_join_errors

try:
    import sil_cpp_runtime as _sil_cpp
except ImportError:
    _sil_cpp = None


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def resolve_speed_tier(max_vel, sil_cfg):
    """Scale handover & jerk thresholds smoothly for .207 speed tiers (0.20..0.50 m/s)."""
    v = float(max_vel)
    tiers = (sil_cfg or {}).get('speed_tiers') or {}
    if v <= 0.25 and 'tier1_low' in tiers:
        base = dict(tiers['tier1_low'])
    elif v <= 0.42 and 'tier2_mid' in tiers:
        base = dict(tiers['tier2_mid'])
    elif 'tier3_fast' in tiers:
        base = dict(tiers['tier3_fast'])
    else:
        base = {}
    handover_min = float(base.get('handover_min_speed_mps', min(0.12, max(0.06, 0.35 * v))))
    handover_min = min(handover_min, max(0.06, 0.45 * v))
    return {
        'max_vel': v,
        'max_acc': float(base.get('max_acc', max(0.25, v + 0.05))),
        'max_jerk': float(base.get('max_jerk', max(0.6, 2.8 * v))),
        'handover_min_speed_mps': handover_min,
        'handover_max_track_err_m': float(base.get('handover_max_track_err_m', 0.16)),
        'handover_max_dist_to_end_m': float(base.get('handover_max_dist_to_end_m', min(1.35, max(0.65, 3.2 * v)))),
        'preplan_distance_m': float(base.get('preplan_distance_m', min(0.75, max(0.40, 2.0 * v)))),
    }


def serialize_trajectory(traj):
    """Convert SmoothTrajectory to pure-numeric pickleable dict (NO Grid reference)."""
    if traj is None:
        return None
    hw = getattr(traj, 'handover_win', None)
    hw_plain = None
    if hw is not None:
        hw_plain = (
            float(hw[0]),
            np.asarray(hw[1], dtype=float).tolist(),
            np.asarray(hw[2], dtype=float).tolist(),
            np.asarray(hw[3], dtype=float).tolist(),
        )
    return {
        'pieces': [(float(s), float(T), np.asarray(c, dtype=float).tolist()) for s, T, c in traj.pieces],
        'duration': float(traj.duration),
        'end': np.asarray(traj.end, dtype=float).tolist(),
        'consumed': int(traj.consumed),
        'join_speeds': [float(x) for x in getattr(traj, 'join_speeds', [])],
        'trajectory_type': str(getattr(traj, 'trajectory_type', 'bspline')),
        'target_yaw': None if getattr(traj, 'target_yaw', None) is None else float(traj.target_yaw),
        'handover_win': hw_plain,
        'bspline_dt': getattr(traj, 'bspline_dt', None),
        'bspline_iters': getattr(traj, 'bspline_iters', None),
        'view_targets': list(getattr(traj, 'view_targets', [])),
        'yaw_trajectory': (traj.yaw_trajectory.payload() if getattr(traj, 'yaw_trajectory', None) is not None else None),
    }


def hydrate_trajectory(payload, live_grid):
    """Rehydrate a lightweight SmoothTrajectory bound to the main process's LIVE grid."""
    if payload is None:
        return None
    traj = SmoothTrajectory.__new__(SmoothTrajectory)
    traj.grid = live_grid
    traj.pieces = [(float(s), float(T), np.asarray(c, dtype=float)) for s, T, c in payload['pieces']]
    traj.duration = float(payload['duration'])
    traj.end = np.asarray(payload['end'], dtype=float)
    traj.consumed = int(payload['consumed'])
    traj.join_speeds = list(payload.get('join_speeds', []))
    traj.trajectory_type = str(payload.get('trajectory_type', 'bspline'))
    traj.target_yaw = payload.get('target_yaw')
    traj.view_targets = list(payload.get('view_targets', []))
    traj.yaw_trajectory = YawTrajectory.from_payload(payload['yaw_trajectory']) if payload.get('yaw_trajectory') else None
    hw = payload.get('handover_win')
    if hw is not None:
        traj.handover_win = (
            float(hw[0]),
            np.asarray(hw[1], dtype=float),
            np.asarray(hw[2], dtype=float),
            np.asarray(hw[3], dtype=float),
        )
    else:
        traj.handover_win = None
    traj.bspline_dt = payload.get('bspline_dt')
    traj.bspline_iters = payload.get('bspline_iters')
    return traj


# ---------------------------------------------------------------------------
# Pure top-level spawn worker functions (zero ROS / threading.Event objects)
# ---------------------------------------------------------------------------

def sil_worker_init():
    """Pre-import heavy numeric modules and yield CPU priority to VINS/50Hz nav."""
    cv2.setNumThreads(1)
    if hasattr(os, 'nice'):
        try:
            os.nice(5)
        except OSError:
            pass


def sil_worker_warmup():
    # Pre-warm OpenCV distanceTransform / connectedComponents and NumPy LAPACK on worker thread
    # so the first in-flight exploration plan does not suffer cold-start latency spikes.
    try:
        dummy = np.ones((16, 16), dtype=np.uint8)
        dummy[0, :] = 0
        cv2.distanceTransform(dummy, cv2.DIST_L2, 5)
        cv2.connectedComponents(dummy, connectivity=8)
        np.linalg.solve(np.eye(6, dtype=float) * 2.0, np.ones((6, 2), dtype=float))
    except Exception:
        pass
    return {'ready': True, 'pid': os.getpid()}


def _compute_route_on_grid(grid, start, target, anticipate_visit=False):
    started = time.monotonic()
    if anticipate_visit:
        grid.visit(start, yaw=getattr(grid, 'heading_hint', None))
    reachable = grid.routes(start)
    route, reason = grid.plan(start, target, reachable)
    approach = target is not None and route is not None
    if target is not None and route is None:
        route, reason = grid.plan(start, reachable=reachable)
    selected_yaw = getattr(grid.policy, 'selected_yaw', None)
    return {
        'route': route or [],
        'reason': reason,
        'approach': bool(approach),
        'target_approach': getattr(grid, '_last_target_approach', None),
        'policy_status': dict(grid.policy.status),
        'selected_yaw': None if selected_yaw is None else float(selected_yaw),
        'view_targets': list(getattr(grid, 'view_targets', [])),
        'started': started,
        'elapsed_ms': (time.monotonic() - started) * 1000.0,
    }


def _grid_from_payload(payload):
    if 'grid_snap' in payload:
        grid = RealFlightSilGrid.from_thread_snapshot(payload['grid_snap'])
    else:
        grid = RealFlightSilGrid.from_worker_payload(payload['grid'])
    fis = payload.get('_fis_cache')
    if fis is not None:
        grid.policy._fis_cache = fis
    return grid


def worker_plan_route(payload):
    """Worker entry for standalone route planning (cpp_thread / spawn / sync)."""
    worker_started = time.perf_counter()
    cpp_eng = payload.get('_cpp_engine')
    job_epoch = int(payload.get('epoch', 0))
    if cpp_eng is not None and _sil_cpp is not None:
        _sil_cpp.set_thread_cancel_context(cpp_eng, job_epoch)
    try:
        grid = _grid_from_payload(payload)
        near_pts = payload.get('near_obstacles')
        if near_pts:
            grid.overlay_near_obstacles(near_pts, float(payload.get('near_inflation_m', 0.20)))
        if payload.get('goal_hint') is not None:
            grid.goal_hint = np.asarray(payload['goal_hint'], dtype=float)
        if payload.get('heading_hint') is not None:
            grid.heading_hint = float(payload['heading_hint'])
        target = None if payload.get('target') is None else np.asarray(payload['target'], dtype=float)
        res = _compute_route_on_grid(
            grid,
            np.asarray(payload['start'], dtype=float),
            target,
            anticipate_visit=bool(payload.get('anticipate_visit', False)),
        )
        res['epoch'] = job_epoch
        res['worker_pid'] = os.getpid()
        motion = payload.get('motion')
        if motion and res['route']:
            fit_started = time.perf_counter()
            planner = SilHandoverPlanner(grid.s, use_process_pool=False)
            trajectory, tail = planner.build_start_trajectory(
                grid, payload['start'], res['route'], motion['height'], motion['max_vel'], motion['max_acc'],
                start_yaw=motion['yaw_state'][0], yaw_start_state=motion['yaw_state'],
                target_yaw=res['selected_yaw'], view_targets=res['view_targets'])
            res['traj_payload'] = serialize_trajectory(trajectory)
            res['route_tail'] = tail
            res['position_yaw_build_ms'] = (time.perf_counter() - fit_started)*1000.0
        res['worker_total_ms'] = (time.perf_counter() - worker_started)*1000.0
        return res
    except PlanCancelled:
        elapsed_ms = (time.perf_counter() - worker_started) * 1000.0
        return {
            'route': [],
            'reason': 'CANCELLED',
            'approach': False,
            'target_approach': None,
            'policy_status': {},
            'selected_yaw': None,
            'view_targets': [],
            'started': time.monotonic(),
            'elapsed_ms': elapsed_ms,
            'worker_total_ms': elapsed_ms,
            'epoch': job_epoch,
            'worker_pid': os.getpid(),
        }
    finally:
        if cpp_eng is not None and _sil_cpp is not None:
            _sil_cpp.set_thread_cancel_context(None, 0)


def worker_build_handover(payload):
    """Worker entry for C2 continuous-handover trajectory construction.

    Supports primary window win1 and automatic fallback_win (Strategy 2B decel retry),
    FUEL time_lb yaw sync, soft_safe string-pull, and ESDF clearance push.
    """
    started = time.monotonic()
    cpp_eng = payload.get('_cpp_engine')
    job_epoch = int(payload.get('epoch', 0))
    if cpp_eng is not None and _sil_cpp is not None:
        _sil_cpp.set_thread_cancel_context(cpp_eng, job_epoch)
    try:
        snap = _grid_from_payload(payload)
        near_pts = payload.get('near_obstacles')
        if near_pts:
            snap.overlay_near_obstacles(near_pts, float(payload.get('near_inflation_m', 0.20)))
        return _worker_build_handover_body(payload, snap, started)
    except PlanCancelled:
        return {
            'status': 'CANCELLED',
            'traj_payload': None,
            'route_tail': [],
            'plan_meta': None,
            'build_ms': (time.monotonic() - started) * 1000.0,
            'retried_decel': False,
            'epoch': job_epoch,
            'worker_pid': os.getpid(),
        }
    finally:
        if cpp_eng is not None and _sil_cpp is not None:
            _sil_cpp.set_thread_cancel_context(None, 0)


def _worker_build_handover_body(payload, snap, started):

    p_h = np.asarray(payload['p_h'], dtype=float)
    v_h = np.asarray(payload['v_h'], dtype=float)
    a_h = np.asarray(payload['a_h'], dtype=float)
    old_end = np.asarray(payload['old_end'], dtype=float)
    route_points = payload.get('route_points') or []
    height = float(payload['height'])
    max_vel = float(payload['max_vel'])
    max_acc = float(payload['max_acc'])
    max_jerk = float(payload['max_jerk'])
    horizon = float(payload['horizon'])
    plan_explore = bool(payload.get('plan_explore', False))
    target_hint = None if payload.get('target_hint') is None else np.asarray(payload['target_hint'], dtype=float)
    trajectory_type = str(payload.get('trajectory_type', 'bspline'))
    fallback_win = payload.get('fallback_win')
    start_yaw = payload.get('start_yaw')
    budget_s = float(payload.get('budget_s', 0.45))

    cached_explore = {}

    def _build_for_window(win_p, win_v, win_a, initial_route, reuse_cached=False):
        if time.monotonic() - started > budget_s:
            return None, [], None, 'BUDGET_EXCEEDED'
        plan_meta = None
        view_targets = list(payload.get('view_targets', []))
        planned_from_ph = False
        cur_route = initial_route
        if plan_explore and reuse_cached and cached_explore.get('route'):
            cur_route = cached_explore['route']
            view_targets = cached_explore['view_targets']
            plan_meta = cached_explore['plan_meta']
            planned_from_ph = cached_explore['planned_from_ph']
        elif plan_explore:
            snap.goal_hint = None if target_hint is None else target_hint[:2].copy()
            snap.heading_hint = (
                math.atan2(win_v[1], win_v[0])
                if float(np.linalg.norm(win_v[:2])) > 0.05
                else (None if start_yaw is None else float(start_yaw))
            )
            snap.yaw_hint = None if start_yaw is None else float(start_yaw)
            ph_cell = snap.cell(win_p)
            use_ph = bool(snap.inside(ph_cell) and snap.safe()[ph_cell])
            plan_origin = win_p if use_ph else old_end
            r_out = _compute_route_on_grid(snap, plan_origin, target_hint, anticipate_visit=True)
            plan_meta = {
                'reason': r_out['reason'],
                'approach': bool(r_out['approach']),
                'target_approach': r_out.get('target_approach'),
                'policy_status': r_out['policy_status'],
                'selected_yaw': r_out['selected_yaw'],
                'view_targets': r_out['view_targets'],
                'grid_version': int(snap.version),
                'cover_version': int(snap.cover_version),
                'plan_ms': float(r_out['elapsed_ms']),
            }
            if not r_out['route']:
                return None, [], plan_meta, 'EMPTY_ROUTE'
            cur_route = r_out['route']
            view_targets = r_out['view_targets']
            planned_from_ph = use_ph
            cached_explore['route'] = cur_route
            cached_explore['view_targets'] = view_targets
            cached_explore['plan_meta'] = plan_meta
            cached_explore['planned_from_ph'] = planned_from_ph
        cur_route = list(cur_route or [])
        if not cur_route:
            return None, [], plan_meta, 'EMPTY_ROUTE'

        p0 = np.array([float(win_p[0]), float(win_p[1]), height], dtype=float)
        end_pt = np.array([float(old_end[0]), float(old_end[1]), height], dtype=float)
        raw_points = [p0]
        raw_consumed = [0]
        distance = 0.0
        first_wp = np.array([float(cur_route[0][0]), float(cur_route[0][1]), height], dtype=float)
        dist_to_old_end = float(np.linalg.norm(end_pt[:2] - p0[:2]))
        d_first = first_wp[:2] - p0[:2]
        n_first = float(np.linalg.norm(d_first))
        n_vh = float(np.linalg.norm(win_v[:2]))
        aligned_first = (
            (float(np.dot(win_v[:2], d_first) / (n_vh * n_first)) >= 0.5)
            if (n_vh > 1e-6 and n_first > 1e-6) else True
        )
        skip_end = (
            planned_from_ph
            or (dist_to_old_end <= 0.45 and snap.line(p0, first_wp))
            or (dist_to_old_end <= 1.35 and aligned_first and snap.line(p0, first_wp))
        )
        if not skip_end:
            end_len = float(np.linalg.norm(end_pt - p0))
            if end_len >= 0.05:
                raw_points.append(end_pt)
                raw_consumed.append(0)
                distance += end_len
        for idx, target in enumerate(cur_route):
            point = np.array([float(target[0]), float(target[1]), height], dtype=float)
            length = float(np.linalg.norm(point - raw_points[-1]))
            if length < 0.05:
                raw_consumed[-1] = idx + 1
                continue
            if distance + length > horizon:
                clipped = raw_points[-1] + (point - raw_points[-1]) * (horizon - distance) / length
                if float(np.linalg.norm(clipped - raw_points[-1])) >= 0.05:
                    raw_points.append(clipped)
                    raw_consumed.append(idx)
                break
            raw_points.append(point)
            raw_consumed.append(idx + 1)
            distance += length
            if distance >= horizon - 0.05:
                break
        if len(raw_points) < 2:
            return None, [], plan_meta, 'FIRST_LEG_NOT_FREE'

        # Preserve ESDF-centered intermediate waypoints (no raw-safe short-segment deletion
        # that would re-tighten the guide polyline onto 0 cm obstacle corners).
        points = raw_points
        kept_consumed = raw_consumed

        if len(points) < 2 or float(np.linalg.norm(points[1] - points[0])) < 0.05 or not snap.line(points[0], points[1]):
            return None, [], plan_meta, 'FIRST_LEG_NOT_FREE'
        d0 = points[1][:2] - points[0][:2]
        len0 = float(np.linalg.norm(d0))
        v_spd = float(np.linalg.norm(win_v[:2]))
        cos_align = float(np.dot(win_v[:2], d0) / (v_spd * len0)) if (v_spd > 1e-6 and len0 > 1e-6) else 1.0
        # Only reject extreme high-speed hairpin reversals upfront; let low/medium-speed
        # turns be certified directly by SmoothTrajectory's convex-hull + kinematic solver.
        if v_spd > 0.55 and cos_align < -0.60:
            return None, [], plan_meta, 'NO_SAFE_CURVE'

        # FUEL time_lb yaw-translation synchronization for significant turns (> 30 deg).
        yaw0 = (float(start_yaw) if start_yaw is not None
                else (math.atan2(win_v[1], win_v[0]) if v_spd > 1e-6 else None))
        yaw_planner_on = bool((payload.get('yaw_planner') or {}).get('enabled', False))
        min_dur = 0.0
        if trajectory_type == 'bspline' and yaw0 is not None:
            leg0_yaw = math.atan2(d0[1], d0[0])
            if yaw_planner_on:
                d_end = points[-1][:2] - points[-2][:2]
                end_yaw = math.atan2(d_end[1], d_end[0]) if float(np.linalg.norm(d_end)) > 1e-6 else leg0_yaw
                dyaw = max(abs(wrap(leg0_yaw - yaw0)), abs(wrap(end_yaw - yaw0)))
            else:
                dyaw = abs(wrap(leg0_yaw - yaw0))
            if dyaw > math.radians(30.0):
                yaw_rate_sync = max(0.35, float((payload.get('yaw_planner') or {}).get('max_rate_rad_s', 0.85)))
                min_dur = min(3.5, dyaw / yaw_rate_sync)

        attempts = []
        if trajectory_type != 'bspline' and len0 > 0.70 and cos_align >= 0.5:
            lb = min(0.50, 0.45 * len0)
            p_bridge = points[0] + (points[1] - points[0]) * (lb / len0)
            attempts.append(
                ([points[0], p_bridge, *points[1:]], [kept_consumed[0], kept_consumed[0], *kept_consumed[1:]])
            )
        attempts.append((points, kept_consumed))

        new_traj = None
        used_consumed = None
        for pts, cons in attempts:
            try:
                cand_traj = SmoothTrajectory(
                    pts, snap, max_vel, max_acc, max_jerk,
                    start_vel=win_v, start_acc=win_a,
                    trajectory_type=trajectory_type, min_duration=min_dur,
                )
                if cons[cand_traj.consumed] <= 0:
                    continue
                new_traj = cand_traj
                used_consumed = cons
                break
            except ValueError:
                continue
        if new_traj is None:
            return None, [], plan_meta, 'NO_SAFE_CURVE'

        if plan_meta is not None and plan_meta.get('selected_yaw') is not None:
            new_traj.target_yaw = plan_meta['selected_yaw']
        new_traj.view_targets = view_targets
        yaw_state = payload.get('yaw_start_state')
        if yaw_state is not None and payload.get('yaw_planner', {}).get('enabled', False):
            try:
                new_traj.yaw_trajectory = build_yaw_trajectory(new_traj, yaw_state, view_targets, payload['yaw_planner'])
            except ValueError:
                return None, [], plan_meta, 'YAW_INFEASIBLE'
        route_tail = [list(pt) for pt in cur_route[used_consumed[new_traj.consumed]:]]
        return new_traj, route_tail, plan_meta, 'OK'

    plan_meta = None
    try:
        new_traj, route_tail, plan_meta, status = _build_for_window(p_h, v_h, a_h, route_points)
        if status == 'OK' and new_traj is not None:
            return {
                'status': 'OK',
                'traj_payload': serialize_trajectory(new_traj),
                'route_tail': route_tail,
                'plan_meta': plan_meta,
                'build_ms': (time.monotonic() - started) * 1000.0,
                'retried_decel': False,
                'epoch': int(payload['epoch']),
                'worker_pid': os.getpid(),
            }
        if status in ('NO_SAFE_CURVE', 'FIRST_LEG_NOT_FREE', 'YAW_INFEASIBLE') and fallback_win is not None:
            t_h2, p_h2, v_h2, a_h2 = fallback_win
            p_h2 = np.asarray(p_h2, dtype=float)
            v_h2 = np.asarray(v_h2, dtype=float)
            a_h2 = np.asarray(a_h2, dtype=float)
            if payload.get('fallback_yaw_start_state') is not None:
                payload['yaw_start_state'] = payload['fallback_yaw_start_state']
            new_traj2, route_tail2, plan_meta2, status2 = _build_for_window(
                p_h2, v_h2, a_h2, route_points, reuse_cached=True)
            if status2 == 'OK' and new_traj2 is not None:
                new_traj2.handover_win = (float(t_h2), p_h2.copy(), v_h2.copy(), a_h2.copy())
                return {
                    'status': 'OK',
                    'traj_payload': serialize_trajectory(new_traj2),
                    'route_tail': route_tail2,
                    'plan_meta': plan_meta2,
                    'build_ms': (time.monotonic() - started) * 1000.0,
                    'retried_decel': True,
                    'epoch': int(payload['epoch']),
                    'worker_pid': os.getpid(),
                }
            status = status2
            plan_meta = plan_meta2
        return {
            'status': status,
            'traj_payload': None,
            'route_tail': [],
            'plan_meta': plan_meta,
            'build_ms': (time.monotonic() - started) * 1000.0,
            'retried_decel': False,
            'epoch': int(payload['epoch']),
            'worker_pid': os.getpid(),
        }
    except ValueError:
        return {
            'status': 'NO_SAFE_CURVE',
            'traj_payload': None,
            'route_tail': [],
            'plan_meta': plan_meta,
            'build_ms': (time.monotonic() - started) * 1000.0,
            'retried_decel': False,
            'epoch': int(payload['epoch']),
            'worker_pid': os.getpid(),
        }


# ---------------------------------------------------------------------------
# Main-process SIL Iter 01-05 Continuous-Handover Planner Controller
# ---------------------------------------------------------------------------

class SilHandoverPlanner:
    """Manages spawn worker pool, trajectories, preplanning, and C2 handovers."""

    def __init__(self, sil_cfg, *, use_process_pool=True, backend='auto', on_fallback=None, on_no_window=None):
        self.cfg = dict(sil_cfg or {})
        self.use_process_pool = bool(use_process_pool)
        self.backend_preference = str(backend)
        self.exec_backend = 'sync'
        self._cpp_engine = None
        self._cpp_fallback_reason = None
        self._fis_cache = IncrementalFISCache()
        self.on_fallback = on_fallback
        self.on_no_window = on_no_window
        self.pool = None
        self.worker_warm = False
        self.worker_pid = None

        self.planning_mode = str(self.cfg.get('planning_mode', 'sync'))
        if self.planning_mode not in ('sync', 'async', 'preplan'):
            self.planning_mode = 'sync'
        self.trajectory_type = str(self.cfg.get('trajectory_type', 'bspline'))
        if self.trajectory_type not in ('bspline', 'bezier'):
            self.trajectory_type = 'bspline'
        self.handover_enabled = bool(self.cfg.get('continuous_handover', False))
        self.look_while_flying = bool(self.cfg.get('look_while_flying', True))
        self.no_directed_scan = bool(self.cfg.get('no_directed_scan', False))

        self.plan_epoch = 0
        self.trajectory_seq = 0
        self.trajectory = None
        self.trajectory_id = None
        self.trajectory_started = 0.0
        self.trajectory_time_offset = 0.0
        self.route = []

        self.plan_future = None
        self.plan_request = None
        self.pending_handover = None
        self._draining_future = None
        self.handover_attempted_traj_id = None
        self.preplan_attempted_traj_id = None
        self._next_handover_retry_t = 0.0
        self._last_handover_meta = None
        self._target_preempt_traj_id = None
        self._target_preempt_count = 0
        self._speed_scaled_retry_traj_id = None
        self._speed_scaled_retry_count = 0
        self._detour_traj_id = None
        self._detour_pending_map_ver = None
        self._detour_submitted_map_ver = None
        self._detour_attempts_on_traj = 0
        self._no_window_logged_key = None
        self.corridor_detour_stats = {
            'far_shrink_seen': 0,
            'requested': 0,
            'submitted': 0,
            'committed': 0,
            'failed': 0,
            'blocked_worker_busy': 0,
            'blocked_no_window': 0,
        }

        self.last_plan_ms = None
        self.last_policy_status = {}
        self.plan_ms_history = deque(maxlen=20)
        self.handover_stats = {'eligible': 0, 'attempted': 0, 'committed': 0, 'fallbacks': {}, 'last': None}

    @property
    def async_enabled(self):
        return self.planning_mode != 'sync'

    @property
    def preplan_enabled(self):
        return self.planning_mode == 'preplan'

    def _compute_explore_lead_s(self):
        """Physically derived handover lead time: p95 + 2*control_dt + scheduling margin."""
        cfg_min = float(self.cfg.get('handover_explore_lead_min_s', 0.35))
        if self.exec_backend == 'cpp_thread':
            p95_s = float(np.percentile(list(self.plan_ms_history), 95)) / 1000.0 if self.plan_ms_history else 0.06
            # 50 Hz control_dt = 0.02 s -> 2*dt + 0.08 s margin = 0.12 s; floor at 0.18 s.
            lead_floor = min(cfg_min, 0.18)
            return float(np.clip(p95_s + 0.12, lead_floor, 0.80))
        p95_s = float(np.percentile(list(self.plan_ms_history), 95)) / 1000.0 if self.plan_ms_history else 0.12
        return float(np.clip(p95_s + 0.18, cfg_min, 0.80))

    def _compute_continuation_lead_s(self):
        cfg_lead = float(self.cfg.get('handover_lead_s', 0.35))
        if self.exec_backend == 'cpp_thread':
            p95_s = float(np.percentile(list(self.plan_ms_history), 95)) / 1000.0 if self.plan_ms_history else 0.05
            return float(min(cfg_lead, max(0.18, p95_s + 0.10)))
        return cfg_lead

    def _bump_epoch(self):
        self.plan_epoch += 1
        if self._cpp_engine is not None:
            self._cpp_engine.set_active_epoch(self.plan_epoch)
        return self.plan_epoch

    def ensure_pool(self):
        if not self.use_process_pool:
            self.exec_backend = 'sync'
            self.worker_warm = True
            return None
        if self.pool is None:
            want_cpp = self.backend_preference in ('auto', 'cpp_thread')
            cpp = (_sil_cpp.get_backend(allow_compile=True)
                   if (want_cpp and _sil_cpp is not None) else None)
            if cpp is not None:
                self._cpp_engine = cpp.create_engine()
                self._cpp_engine.set_active_epoch(self.plan_epoch)
                self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='sil_cpp_worker')
                self.exec_backend = 'cpp_thread'
                self._cpp_fallback_reason = None
            else:
                self._cpp_fallback_reason = (
                    'disabled_by_preference' if not want_cpp
                    else (_sil_cpp.backend_error() if _sil_cpp is not None else 'runtime_missing')
                )
                ctx = multiprocessing.get_context('spawn')
                self.pool = ProcessPoolExecutor(max_workers=1, mp_context=ctx, initializer=sil_worker_init)
                self.exec_backend = 'python_process'
        return self.pool

    def warmup(self, timeout_s=15.0):
        """Fix-8: Pre-warm GIL-free C++ thread engine or fallback spawn worker before takeoff."""
        if not self.use_process_pool:
            self.exec_backend = 'sync'
            self.worker_warm = True
            self.worker_pid = os.getpid()
            return True
        pool = self.ensure_pool()
        fut = pool.submit(sil_worker_warmup)
        res = fut.result(timeout=timeout_s)
        self.worker_warm = bool(res.get('ready'))
        self.worker_pid = res.get('pid')
        return self.worker_warm

    def shutdown(self):
        self.invalidate('SHUTDOWN')
        if self.pool is not None:
            wait_pool = (self.exec_backend == 'cpp_thread')
            self.pool.shutdown(wait=wait_pool, cancel_futures=True)
            self.pool = None
        if self._cpp_engine is not None:
            self._cpp_engine.close()
            self._cpp_engine = None
        self._fis_cache.reset()
        self.worker_warm = False

    def set_mode(self, *, planning_mode=None, trajectory_type=None, handover=None, no_directed_scan=None):
        self.invalidate('MODE_SWITCH')
        if planning_mode is not None:
            if planning_mode not in ('sync', 'async', 'preplan'):
                raise ValueError('planning_mode must be sync, async or preplan')
            self.planning_mode = planning_mode
        if trajectory_type is not None:
            if trajectory_type not in ('bspline', 'bezier'):
                raise ValueError('trajectory_type must be bspline or bezier')
            self.trajectory_type = trajectory_type
        if handover is not None:
            self.handover_enabled = bool(handover)
        if no_directed_scan is not None:
            self.no_directed_scan = bool(no_directed_scan)

    def _record_fallback(self, reason, cand=None, **extra):
        fb = self.handover_stats.setdefault('fallbacks', {})
        fb[reason] = fb.get(reason, 0) + 1
        payload = {'reason': reason, **extra}
        if isinstance(cand, dict):
            payload.setdefault('old_traj_id', cand.get('old_traj_id'))
            payload.setdefault('source', cand.get('source'))
            if cand.get('source') == 'corridor_detour' and reason != 'DETOUR_SUPERSEDED':
                self.corridor_detour_stats['failed'] += 1
        self.handover_stats['last'] = payload
        if callable(self.on_fallback):
            try:
                self.on_fallback(dict(payload))
            except Exception:
                pass
        return payload

    def invalidate(self, reason='INVALIDATED'):
        self._bump_epoch()
        if self.pending_handover is not None:
            cand = self.pending_handover
            self.pending_handover = None
            fut = cand.get('future')
            if fut is not None:
                fut.cancel()
            self._record_fallback(reason, cand)
        if self.plan_future is not None:
            self.plan_future.cancel()
            self.plan_future = None
        self.plan_request = None

    def clear_motion(self, reason='STOP'):
        self.invalidate(reason)
        if reason in ('USER_RESET', 'SHUTDOWN', 'MODE_SWITCH'):
            self._fis_cache.reset()
        self.trajectory = None
        self.trajectory_id = None
        self.trajectory_time_offset = 0.0
        self.route = []
        self.handover_attempted_traj_id = None
        self.preplan_attempted_traj_id = None
        self._next_handover_retry_t = 0.0
        self._speed_scaled_retry_traj_id = None
        self._speed_scaled_retry_count = 0
        self._detour_traj_id = None
        self._detour_pending_map_ver = None
        self._detour_submitted_map_ver = None
        self._detour_attempts_on_traj = 0
        self._no_window_logged_key = None

    def logical_elapsed(self, now):
        """Unified trajectory parameter time accounting for soft-slowdown time dilation."""
        if self.trajectory is None:
            return 0.0
        return max(0.0, float(now) - self.trajectory_started - self.trajectory_time_offset)

    def advance_time_dilation(self, delta_s):
        """Advance logical clock offset during soft slowdown and shift pending handover deadlines."""
        d = max(0.0, float(delta_s))
        if d <= 0.0 or self.trajectory is None:
            return
        self.trajectory_time_offset += d
        cand = self.pending_handover
        if cand is not None:
            cand['t_h_abs'] = float(cand['t_h_abs']) + d
            if cand.get('fallback_t_h_abs') is not None:
                cand['fallback_t_h_abs'] = float(cand['fallback_t_h_abs']) + d

    def worker_busy(self):
        if self._draining_future is not None:
            if not self._draining_future.done():
                return True
            self._draining_future = None
        if self.plan_future is not None and not self.plan_future.done():
            return True
        if self.pending_handover is not None:
            fut = self.pending_handover.get('future')
            if fut is not None and not fut.done():
                return True
        return False

    def build_start_trajectory(self, grid, start_pos, route, height, max_vel, max_acc,
                               *, start_yaw=None, target_yaw=None, yaw_start_state=None, view_targets=None):
        """Build stationary-start SmoothTrajectory (B-spline or Bezier) bound to live grid."""
        tier = resolve_speed_tier(max_vel, self.cfg)
        max_jerk = tier['max_jerk']
        horizon = float(self.cfg.get('continuous_horizon_m', 2.5))
        p0 = np.array([float(start_pos[0]), float(start_pos[1]), float(height)], dtype=float)
        points = [p0]
        consumed_map = [0]
        dist = 0.0
        for idx, wp in enumerate(route):
            pt = np.array([float(wp[0]), float(wp[1]), float(height)], dtype=float)
            seg_len = float(np.linalg.norm(pt - points[-1]))
            if seg_len < 0.05:
                consumed_map[-1] = idx + 1
                continue
            if dist + seg_len > horizon:
                clipped = points[-1] + (pt - points[-1]) * (horizon - dist) / seg_len
                if float(np.linalg.norm(clipped - points[-1])) >= 0.05:
                    points.append(clipped)
                    consumed_map.append(idx)
                break
            points.append(pt)
            consumed_map.append(idx + 1)
            dist += seg_len
            if dist >= horizon - 0.05:
                break
        if len(points) < 2 or not grid.line(points[0], points[1]):
            return None, list(route)
        min_dur = 0.0
        if self.trajectory_type == 'bspline' and self.no_directed_scan and start_yaw is not None and target_yaw is not None:
            dyaw = abs(wrap(float(target_yaw) - float(start_yaw)))
            if dyaw > math.radians(45.0):
                yaw_rate_sync = max(0.35, float((self.cfg.get('yaw_planner') or {}).get('max_rate_rad_s', 0.85)))
                min_dur = min(3.5, dyaw / yaw_rate_sync)
        try:
            traj = SmoothTrajectory(
                points, grid, max_vel, max_acc, max_jerk,
                trajectory_type=self.trajectory_type, min_duration=min_dur,
            )
        except ValueError:
            return None, list(route)
        if target_yaw is not None:
            traj.target_yaw = float(target_yaw)
        if view_targets is None:
            view_targets = ([{'point': list(route[-1][:2]), 'yaw': float(target_yaw)}]
                            if target_yaw is not None and route else [])
        traj.view_targets = list(view_targets)
        state = yaw_start_state if yaw_start_state is not None else [float(start_yaw or 0.0), 0.0, 0.0]
        try:
            traj.yaw_trajectory = build_yaw_trajectory(traj, state, view_targets, self.cfg.get('yaw_planner', {}))
        except ValueError:
            return None, list(route)
        traj.input_points_count = len(points)
        traj.route_len_in = len(route)
        tail = [list(wp) for wp in route[consumed_map[traj.consumed]:]]
        return traj, tail

    def start_trajectory(self, traj, now, route_tail=None):
        self.trajectory_seq += 1
        self.trajectory = traj
        self.trajectory_id = self.trajectory_seq
        self.trajectory_started = float(now)
        self.trajectory_time_offset = 0.0
        self.route = list(route_tail or [])
        self.handover_attempted_traj_id = None
        self.preplan_attempted_traj_id = None
        self._next_handover_retry_t = 0.0
        self._speed_scaled_retry_traj_id = self.trajectory_id
        self._speed_scaled_retry_count = 0
        self._detour_traj_id = self.trajectory_id
        self._detour_pending_map_ver = None
        self._detour_submitted_map_ver = None
        self._detour_attempts_on_traj = 0
        self._no_window_logged_key = None
        return self.trajectory_id

    def submit_route_plan(self, grid, start_pos, target, *, anticipate_visit=False,
                          early=False, near_obstacles=None, near_inflation_m=0.20,
                          heading_hint=None, motion=None):
        if self.worker_busy():
            return False
        pool = self.ensure_pool() if self.use_process_pool else None
        use_cpp_thread = (self.use_process_pool and self.exec_backend == 'cpp_thread')
        if use_cpp_thread and self._cpp_engine is not None:
            self._cpp_engine.set_active_epoch(self.plan_epoch)
        payload = {
            ('grid_snap' if use_cpp_thread else 'grid'): (
                grid.to_thread_snapshot() if use_cpp_thread else grid.to_worker_payload()
            ),
            'start': np.asarray(start_pos, dtype=float)[:2].tolist(),
            'target': None if target is None else np.asarray(target, dtype=float)[:2].tolist(),
            'anticipate_visit': bool(anticipate_visit),
            'epoch': self.plan_epoch,
            'near_obstacles': near_obstacles,
            'near_inflation_m': float(near_inflation_m),
            'goal_hint': None if target is None else np.asarray(target, dtype=float)[:2].tolist(),
            'heading_hint': heading_hint,
            'motion': motion,
        }
        if use_cpp_thread:
            payload['_cpp_engine'] = self._cpp_engine
            payload['_fis_cache'] = self._fis_cache
        if not self.use_process_pool:
            res = worker_plan_route(payload)
            if res.get('reason') != 'NO_SAFE_CONNECTED_SPACE':
                self.last_plan_ms = float(res.get('worker_total_ms', res['elapsed_ms']))
                self.plan_ms_history.append(self.last_plan_ms)
            self.plan_request = {'epoch': self.plan_epoch, 'early': bool(early), 'sync_result': res}
            self.plan_future = None
            return True
        self.plan_future = pool.submit(worker_plan_route, payload)
        self.plan_request = {'epoch': self.plan_epoch, 'early': bool(early)}
        return True

    def poll_route_plan(self):
        if self.plan_request is None:
            return None
        if 'sync_result' in self.plan_request:
            res = self.plan_request['sync_result']
            req = self.plan_request
            self.plan_request = None
            if req['epoch'] != self.plan_epoch:
                return None
            self.last_policy_status = dict(res.get('policy_status', {}))
            return res, req
        if self.plan_future is None or not self.plan_future.done():
            return None
        fut = self.plan_future
        req = self.plan_request
        self.plan_future = None
        self.plan_request = None
        try:
            res = fut.result()
        except Exception:
            return None
        if req['epoch'] != self.plan_epoch or res.get('epoch') != self.plan_epoch:
            return None
        if res.get('reason') != 'NO_SAFE_CONNECTED_SPACE':
            self.last_plan_ms = float(res.get('worker_total_ms', res['elapsed_ms']))
            self.plan_ms_history.append(self.last_plan_ms)
        self.last_policy_status = dict(res.get('policy_status', {}))
        return res, req

    def select_handover_time(self, traj, elapsed, lead_s, max_vel, max_acc=0.25,
                             *, allow_any_piece=False, prefer_earliest=False, max_t_rel=None):
        tier = resolve_speed_tier(max_vel, self.cfg)
        min_spd = tier['handover_min_speed_mps']
        max_dist = tier['handover_max_dist_to_end_m']
        pieces = getattr(traj, 'pieces', None) or []
        start_last = float(pieces[-1][0]) if pieces else 0.0
        last_len = (float(np.linalg.norm(pieces[-1][2][-1][:2] - pieces[-1][2][0][:2]))
                    if pieces else 0.0)
        # B-spline spans are short (<= 0.65m); only lock to last piece for long Bezier legs.
        require_last = (not allow_any_piece) and len(pieces) > 1 and last_len > 0.65
        if require_last and elapsed < start_last:
            return None, 'NOT_ON_LAST_PIECE'
        t_lo = max(start_last, float(elapsed) + float(lead_s)) if require_last else (float(elapsed) + float(lead_s))
        t_cap = float(traj.duration) - 0.45
        if max_t_rel is not None:
            t_cap = min(t_cap, float(max_t_rel))
        if t_lo > t_cap + 1e-9:
            return None, 'NO_HIGH_SPEED_WINDOW'
        mv = max(0.1, float(max_vel))
        ma = max(0.1, float(max_acc))
        cands = []
        t_rel = t_cap
        while t_rel >= t_lo - 1e-9:
            t_q = max(t_lo, t_rel)
            p_h, v_h, a_h = traj.sample(t_q)
            spd = float(np.linalg.norm(v_h[:2]))
            dist = float(np.linalg.norm(p_h[:2] - traj.end[:2]))
            if spd >= min_spd and (allow_any_piece or dist <= max_dist):
                a_par = float(np.dot(v_h[:2], a_h[:2])) / max(spd, 1e-6)
                if not (a_par > 0.0 and spd + a_par * 0.6 > mv - 1e-3):
                    acc = float(np.linalg.norm(a_h[:2]))
                    cands.append((t_q, p_h.copy(), v_h.copy(), a_h.copy(), spd, acc, dist, a_par))
            t_rel -= 0.05
        if not cands:
            return None, 'NO_HIGH_SPEED_WINDOW'
        if prefer_earliest:
            span_t = max(0.25, t_cap - t_lo)
            best = min(
                cands,
                key=lambda c: (
                    2.0 * (c[0] - t_lo) / span_t
                    + 0.4 * c[5] / ma
                    + 0.2 * max(0.0, c[7]) / ma
                ),
            )
            return best[:4], 'OK'
        target_spd = 0.85 * mv
        best = min(
            cands,
            key=lambda c: (
                1.2 * max(0.0, target_spd - c[4]) / mv
                + 0.6 * c[5] / ma
                + 0.2 * max(0.0, c[7]) / ma
                + 0.15 * c[6] / max(0.25, max_dist)
            ),
        )
        return best[:4], 'OK'

    def select_decel_handover_time(self, traj, win1, max_vel, max_acc=0.25):
        """Strategy 2B: pick a secondary slower deceleration point t_h2 after t_h1."""
        tier = resolve_speed_tier(max_vel, self.cfg)
        min_spd = tier['handover_min_speed_mps']
        max_dist = tier['handover_max_dist_to_end_m']
        t1, _, v1, _ = win1
        v1_spd = float(np.linalg.norm(v1[:2]))
        if v1_spd <= min_spd * 1.35:
            return None
        t_lo = float(t1) + 0.25
        t_cap = float(traj.duration) - 0.30
        if t_lo > t_cap + 1e-9:
            return None
        mv = max(0.1, float(max_vel))
        ma = max(0.1, float(max_acc))
        hi_spd = min(0.58 * mv, 0.72 * v1_spd)
        if hi_spd < min_spd:
            return None
        cands = []
        t_rel = t_lo
        while t_rel <= t_cap + 1e-9:
            t_q = min(t_cap, t_rel)
            p_h, v_h, a_h = traj.sample(t_q)
            spd = float(np.linalg.norm(v_h[:2]))
            dist = float(np.linalg.norm(p_h[:2] - traj.end[:2]))
            if min_spd <= spd <= hi_spd and dist <= max_dist:
                a_par = float(np.dot(v_h[:2], a_h[:2])) / max(spd, 1e-6)
                if not (a_par > 0.0 and spd + a_par * 0.6 > mv - 1e-3):
                    acc = float(np.linalg.norm(a_h[:2]))
                    cands.append((t_q, p_h.copy(), v_h.copy(), a_h.copy(), spd, acc))
            t_rel += 0.05
        if not cands:
            return None
        target_spd = max(min_spd, min(0.45 * mv, 0.55 * v1_spd))
        span_t = max(0.25, t_cap - t_lo)
        best = min(
            cands,
            key=lambda c: (
                1.0 * abs(c[4] - target_spd) / mv
                + 0.45 * c[5] / ma
                + 0.25 * (c[0] - t_lo) / span_t
            ),
        )
        return best[:4]

    def heading_limits(self, new_traj, cand):
        """Speed-graded heading gates for hull-certified B-spline handovers."""
        base_h = math.radians(float(self.cfg.get('handover_max_heading_deg', 40.0)))
        src = cand.get('source') if isinstance(cand, dict) else None
        if getattr(new_traj, 'trajectory_type', None) == 'bspline' and src in (
            'explore_preplan', 'route_continuation', 'target_preempt', 'corridor_detour'
        ):
            v_h = cand.get('v_h')
            v_spd = float(np.linalg.norm(np.asarray(v_h, dtype=float)[:2])) if v_h is not None else 0.0
            t_v = float(np.clip((v_spd - 0.60) / 0.30, 0.0, 1.0))
            graded_h = math.radians(70.0 - 15.0 * t_v)
            max_h = max(base_h, graded_h)
            max_yaw_h = max(max_h + math.radians(15.0), math.radians(65.0))
            return max_h, max_yaw_h
        max_yaw_h = max(base_h, math.radians(60.0)) if self.no_directed_scan else base_h
        return base_h, max_yaw_h

    def check_target_preempt(self, now, target_hint, target_token, grid):
        """Strategy 4: immediately preempt stale exploration handover when target appears."""
        if not self.handover_enabled or not self.preplan_enabled:
            return False
        traj = self.trajectory
        traj_id = self.trajectory_id
        if traj is None or traj_id is None or target_hint is None:
            return False
        target_xy = np.asarray(target_hint, dtype=float)[:2]
        if float(np.linalg.norm(traj.end[:2] - target_xy)) < 0.12:
            return False
        elapsed = self.logical_elapsed(now)
        if traj.duration - elapsed < 0.70:
            return False
        if self._target_preempt_traj_id != traj_id:
            self._target_preempt_traj_id = traj_id
            self._target_preempt_count = 0
        if self._target_preempt_count >= 2:
            return False

        t_cell = grid.cell(target_xy)
        live_safe = bool(grid.inside(t_cell) and grid.safe()[t_cell])
        shift_tol = float(self.cfg.get('handover_target_shift_m', 0.20))

        cand = self.pending_handover
        if cand is not None and cand.get('old_traj_id') == traj_id and now < float(cand.get('t_h_abs', now)):
            stale_no_cand = not bool(cand.get('had_candidate', False))
            prior = cand.get('target_hint')
            stale_moved = (
                cand.get('target_token') != target_token
                or prior is None
                or float(np.linalg.norm(prior - target_xy)) > shift_tol
            )
            stale_safe = (not bool(cand.get('snap_target_safe', False))) and live_safe
            if stale_no_cand or stale_moved or stale_safe:
                self._bump_epoch()
                fut = cand.get('future')
                if fut is not None:
                    fut.cancel()
                    if not fut.done():
                        self._draining_future = fut
                self.pending_handover = None
                self.handover_attempted_traj_id = None
                self._target_preempt_count += 1
                return True
        elif self.handover_attempted_traj_id == traj_id:
            prev = self._last_handover_meta
            if (prev is None or prev[0] != traj_id or not prev[1]
                    or prev[2] != target_token or (not prev[3] and live_safe)):
                self.handover_attempted_traj_id = None
                self._target_preempt_count += 1
                return True
        return False

    def request_corridor_detour(self, now, map_version):
        """Plan B: schedule an online C2 detour for far-term map shrink without braking.

        Independent from target_preempt quota and handover_attempted_traj_id.
        Cancels any stale pending handover built on an older map version.
        """
        if not self.handover_enabled or not self.preplan_enabled:
            return False
        traj = self.trajectory
        traj_id = self.trajectory_id
        if traj is None or traj_id is None:
            return False
        mver = int(map_version)
        if self._detour_traj_id != traj_id:
            self._detour_traj_id = traj_id
            self._detour_pending_map_ver = None
            self._detour_submitted_map_ver = None
            self._detour_attempts_on_traj = 0
        if self._detour_attempts_on_traj >= 3:
            return False
        if self._detour_submitted_map_ver == mver or self._detour_pending_map_ver == mver:
            return False

        cand = self.pending_handover
        if cand is not None and cand.get('old_traj_id') == traj_id:
            if cand.get('source') == 'corridor_detour':
                # Never self-cancel an in-flight corridor detour on map_version + 1;
                # Gate 6 certifies it against the LIVE map before commit.
                return False
            self._bump_epoch()
            fut = cand.get('future')
            if fut is not None:
                fut.cancel()
                if not fut.done():
                    self._draining_future = fut
            self.pending_handover = None
            self._record_fallback('DETOUR_SUPERSEDED', cand, new_map_ver=mver)

        self._detour_pending_map_ver = mver
        self.corridor_detour_stats['requested'] += 1
        return True

    def maybe_submit_corridor_detour(self, now, grid, live_pos, live_yaw, height, max_vel, max_acc,
                                     *, near_window_s=1.5, target_hint=None, target_token=None,
                                     near_obstacles=None, near_inflation_m=0.20):
        """Submit waiting corridor-detour C2 handover once worker is idle."""
        if not self.handover_enabled or not self.preplan_enabled:
            return False
        if self._detour_pending_map_ver is None:
            return False
        traj = self.trajectory
        traj_id = self.trajectory_id
        if traj is None or traj_id is None or self._detour_traj_id != traj_id:
            self._detour_pending_map_ver = None
            return False
        if self.pending_handover is not None or self.worker_busy():
            if self.worker_busy():
                self.corridor_detour_stats['blocked_worker_busy'] += 1
            return False
        if self._detour_attempts_on_traj >= 3:
            self._detour_pending_map_ver = None
            return False

        elapsed = self.logical_elapsed(now)
        tier = resolve_speed_tier(max_vel, self.cfg)
        p_ref, _, _ = traj.sample(elapsed)
        if float(np.linalg.norm(p_ref[:2] - np.asarray(live_pos, dtype=float)[:2])) >= tier['handover_max_track_err_m']:
            return False

        lead_s = self._compute_explore_lead_s()
        # Handover must occur inside the certified safe near-term prefix.
        max_t_rel = elapsed + max(lead_s + 0.25, float(near_window_s) - 0.15)
        win, _skip = self.select_handover_time(
            traj, elapsed, lead_s, max_vel, max_acc,
            allow_any_piece=True, prefer_earliest=True, max_t_rel=max_t_rel,
        )
        if win is None:
            self._detour_pending_map_ver = None
            self._detour_submitted_map_ver = int(grid.version)
            self._detour_attempts_on_traj += 1
            self.corridor_detour_stats['blocked_no_window'] += 1
            self.corridor_detour_stats['failed'] += 1
            return False

        t_h_rel, p_h, v_h, a_h = win
        fallback_win = self.select_decel_handover_time(traj, win, max_vel, max_acc)
        if fallback_win is not None and float(fallback_win[0]) > max_t_rel:
            fallback_win = None
        fb_plain = None if fallback_win is None else (
            float(fallback_win[0]),
            fallback_win[1].tolist(),
            fallback_win[2].tolist(),
            fallback_win[3].tolist(),
        )
        t_hint_arr = None if target_hint is None else np.asarray(target_hint, dtype=float)[:2].copy()
        snap_target_safe = False
        if t_hint_arr is not None:
            tc = grid.cell(t_hint_arr)
            snap_target_safe = bool(grid.inside(tc) and grid.safe()[tc])

        mver = int(grid.version)
        self._detour_pending_map_ver = None
        self._detour_submitted_map_ver = mver
        self._detour_attempts_on_traj += 1
        self.corridor_detour_stats['submitted'] += 1
        self.handover_stats['eligible'] += 1
        self.handover_stats['attempted'] += 1

        pool = self.ensure_pool() if self.use_process_pool else None
        use_cpp_thread = (self.use_process_pool and self.exec_backend == 'cpp_thread')
        if use_cpp_thread and self._cpp_engine is not None:
            self._cpp_engine.set_active_epoch(self.plan_epoch)

        job_payload = {
            ('grid_snap' if use_cpp_thread else 'grid'): (
                grid.to_thread_snapshot() if use_cpp_thread else grid.to_worker_payload()
            ),
            'p_h': p_h.tolist(),
            'v_h': v_h.tolist(),
            'a_h': a_h.tolist(),
            'old_end': traj.end.tolist(),
            'route_points': [],
            'height': float(height),
            'max_vel': float(max_vel),
            'max_acc': float(max_acc),
            'max_jerk': float(tier['max_jerk']),
            'horizon': float(self.cfg.get('continuous_horizon_m', 2.5)),
            'plan_explore': True,
            'target_hint': None if t_hint_arr is None else t_hint_arr.tolist(),
            'trajectory_type': self.trajectory_type,
            'fallback_win': fb_plain,
            'fallback_yaw_start_state': (list(traj.yaw_trajectory.sample(float(fallback_win[0])))
                                         if fallback_win is not None and getattr(traj, 'yaw_trajectory', None) is not None else None),
            'start_yaw': float(live_yaw),
            'view_targets': list(getattr(traj, 'view_targets', [])),
            'yaw_planner': dict(self.cfg.get('yaw_planner', {})),
            'yaw_start_state': (list(traj.yaw_trajectory.sample(float(t_h_rel)))
                                if getattr(traj, 'yaw_trajectory', None) is not None else None),
            'epoch': self.plan_epoch,
            'near_obstacles': near_obstacles,
            'near_inflation_m': float(near_inflation_m),
        }
        if use_cpp_thread:
            job_payload['_cpp_engine'] = self._cpp_engine
            job_payload['_fis_cache'] = self._fis_cache

        if self.use_process_pool:
            fut = pool.submit(worker_build_handover, job_payload)
            sync_res = None
        else:
            fut = None
            sync_res = worker_build_handover(job_payload)

        t_base = float(self.trajectory_started + self.trajectory_time_offset)
        self.pending_handover = {
            'old_traj_id': traj_id,
            'epoch': self.plan_epoch,
            'source': 'corridor_detour',
            'map_version': mver,
            't_h_rel': float(t_h_rel),
            't_h_abs': float(t_base + t_h_rel),
            'p_h': p_h.copy(),
            'v_h': v_h.copy(),
            'a_h': a_h.copy(),
            'old_tangent': math.atan2(v_h[1], v_h[0]),
            'had_candidate': target_hint is not None,
            'target_hint': t_hint_arr,
            'target_token': target_token,
            'snap_target_safe': snap_target_safe,
            'future': fut,
            'sync_result': sync_res,
            'fallback_t_h_abs': None if fallback_win is None else float(t_base + fallback_win[0]),
            'retried_decel': False,
        }
        return True

    def maybe_submit_handover(self, now, grid, live_pos, live_yaw, height, max_vel, max_acc,
                              *, target_hint=None, target_token=None, near_obstacles=None,
                              near_inflation_m=0.20, speed_scale=1.0):
        if not self.handover_enabled or not self.preplan_enabled:
            return False
        if self._detour_pending_map_ver is not None:
            return False
        if target_hint is not None:
            self.check_target_preempt(now, target_hint, target_token, grid)
        if self.pending_handover is not None or self.worker_busy():
            return False
        traj = self.trajectory
        traj_id = self.trajectory_id
        if traj is None or traj_id is None:
            return False
        is_speed_retry = bool(
            self._speed_scaled_retry_traj_id == traj_id and self._speed_scaled_retry_count > 0
        )
        # During a deferred retry after HANDOVER_SPEED_SCALED, wait until full speed resumes.
        if is_speed_retry and float(speed_scale) < 0.98:
            return False
        elapsed = self.logical_elapsed(now)
        target_preempt = bool(
            target_hint is not None
            and float(np.linalg.norm(traj.end[:2] - np.asarray(target_hint, dtype=float)[:2])) >= 0.12
        )
        if not target_preempt and float(now) < float(self._next_handover_retry_t):
            return False
        if not target_preempt and elapsed < 0.35 and traj.duration > 1.5:
            return False
        tier = resolve_speed_tier(max_vel, self.cfg)
        p_ref, _, _ = traj.sample(max(0.0, elapsed))
        if float(np.linalg.norm(p_ref[:2] - np.asarray(live_pos, dtype=float)[:2])) >= tier['handover_max_track_err_m']:
            return False

        if self.route and not target_preempt:
            # Validate cached tail against LIVE safe mask & ESDF clearance so a stale
            # route from an earlier map never pulls the aircraft onto an expanded inflation edge.
            live_safe = grid.safe()
            live_esdf = grid.esdf_obs()[0] if hasattr(grid, 'esdf_obs') else None
            route_ok = True
            check_pts = list(self.route[:4])
            if len(self.route) > 4:
                check_pts.append(self.route[-1])
            for pt_r in check_pts:
                rc = grid.cell(pt_r)
                if not grid.inside(rc) or not live_safe[rc]:
                    route_ok = False
                    break
                if live_esdf is not None and float(live_esdf[rc]) < 0.08:
                    route_ok = False
                    break
            if route_ok and len(self.route) >= 2:
                if not grid.line(self.route[0], self.route[1], live_safe):
                    route_ok = False
            if not route_ok:
                self.route = []

        if self.route and not target_preempt:
            source = 'route_continuation'
            plan_explore = False
            lead_s = self._compute_continuation_lead_s()
            route_pts = [list(pt) for pt in self.route]
        else:
            source = 'target_preempt' if (target_preempt and self.route) else 'explore_preplan'
            plan_explore = True
            lead_s = self._compute_explore_lead_s()
            route_pts = []

        if is_speed_retry and (float(traj.duration) - elapsed) < (lead_s + 0.45):
            self.handover_attempted_traj_id = traj_id
            self._record_fallback(
                'HANDOVER_SPEED_RETRY_NO_WINDOW',
                {'old_traj_id': traj_id, 'source': source},
                remaining_s=round(max(0.0, float(traj.duration) - elapsed), 2),
            )
            return False

        win, skip_reason = self.select_handover_time(
            traj, elapsed, lead_s, max_vel, max_acc,
            allow_any_piece=(target_preempt or is_speed_retry),
            prefer_earliest=is_speed_retry,
        )
        if win is None:
            nw_key = (traj_id, str(skip_reason))
            if self._no_window_logged_key != nw_key:
                self._no_window_logged_key = nw_key
                if callable(self.on_no_window):
                    try:
                        self.on_no_window({
                            'traj_id': traj_id,
                            'source': source,
                            'elapsed_s': round(float(elapsed), 2),
                            'duration_s': round(float(traj.duration), 2),
                            'remaining_s': round(max(0.0, float(traj.duration) - float(elapsed)), 2),
                            'lead_s': round(float(lead_s), 2),
                            'skip_reason': str(skip_reason),
                            'plan_explore': bool(plan_explore),
                        })
                    except Exception:
                        pass
            if is_speed_retry:
                self._next_handover_retry_t = float(now) + 0.25
                self._record_fallback(
                    'HANDOVER_SPEED_RETRY_NO_WINDOW',
                    {'old_traj_id': traj_id, 'source': source},
                    skip_reason=skip_reason,
                    remaining_s=round(max(0.0, float(traj.duration) - elapsed), 2),
                )
            elif not plan_explore:
                self._next_handover_retry_t = float(now) + 0.25
                self._record_fallback(skip_reason, {'old_traj_id': traj_id, 'source': source})
            else:
                self._next_handover_retry_t = float(now) + 0.20
            return False

        t_h_rel, p_h, v_h, a_h = win
        if not target_preempt and not is_speed_retry and t_h_rel - elapsed > lead_s + 0.45:
            return False

        fallback_win = self.select_decel_handover_time(traj, win, max_vel, max_acc)
        fb_plain = None if fallback_win is None else (
            float(fallback_win[0]),
            fallback_win[1].tolist(),
            fallback_win[2].tolist(),
            fallback_win[3].tolist(),
        )
        t_hint_arr = None if target_hint is None else np.asarray(target_hint, dtype=float)[:2].copy()
        snap_target_safe = False
        if t_hint_arr is not None:
            tc = grid.cell(t_hint_arr)
            snap_target_safe = bool(grid.inside(tc) and grid.safe()[tc])

        self.handover_stats['eligible'] += 1
        self.handover_stats['attempted'] += 1
        self.handover_attempted_traj_id = traj_id
        self._last_handover_meta = (traj_id, target_hint is not None, target_token, snap_target_safe)

        pool = self.ensure_pool() if self.use_process_pool else None
        use_cpp_thread = (self.use_process_pool and self.exec_backend == 'cpp_thread')
        if use_cpp_thread and self._cpp_engine is not None:
            self._cpp_engine.set_active_epoch(self.plan_epoch)

        job_payload = {
            ('grid_snap' if use_cpp_thread else 'grid'): (
                grid.to_thread_snapshot() if use_cpp_thread else grid.to_worker_payload()
            ),
            'p_h': p_h.tolist(),
            'v_h': v_h.tolist(),
            'a_h': a_h.tolist(),
            'old_end': traj.end.tolist(),
            'route_points': route_pts,
            'height': float(height),
            'max_vel': float(max_vel),
            'max_acc': float(max_acc),
            'max_jerk': float(tier['max_jerk']),
            'horizon': float(self.cfg.get('continuous_horizon_m', 2.5)),
            'plan_explore': plan_explore,
            'target_hint': None if (not plan_explore or t_hint_arr is None) else t_hint_arr.tolist(),
            'trajectory_type': self.trajectory_type,
            'fallback_win': fb_plain,
            'fallback_yaw_start_state': (list(traj.yaw_trajectory.sample(float(fallback_win[0])))
                                         if fallback_win is not None and getattr(traj, 'yaw_trajectory', None) is not None else None),
            'start_yaw': float(live_yaw),
            'view_targets': list(getattr(traj, 'view_targets', [])),
            'yaw_planner': dict(self.cfg.get('yaw_planner', {})),
            'yaw_start_state': (list(traj.yaw_trajectory.sample(float(t_h_rel)))
                                if getattr(traj, 'yaw_trajectory', None) is not None else None),
            'epoch': self.plan_epoch,
            'near_obstacles': near_obstacles,
            'near_inflation_m': float(near_inflation_m),
        }
        if use_cpp_thread:
            job_payload['_cpp_engine'] = self._cpp_engine
            job_payload['_fis_cache'] = self._fis_cache

        if self.use_process_pool:
            fut = pool.submit(worker_build_handover, job_payload)
            sync_res = None
        else:
            fut = None
            sync_res = worker_build_handover(job_payload)

        t_base = float(self.trajectory_started + self.trajectory_time_offset)
        self.pending_handover = {
            'old_traj_id': traj_id,
            'epoch': self.plan_epoch,
            'source': source,
            'map_version': int(grid.version),
            't_h_rel': float(t_h_rel),
            't_h_abs': float(t_base + t_h_rel),
            'p_h': p_h.copy(),
            'v_h': v_h.copy(),
            'a_h': a_h.copy(),
            'old_tangent': math.atan2(v_h[1], v_h[0]),
            'had_candidate': target_hint is not None,
            'target_hint': t_hint_arr,
            'target_token': target_token,
            'snap_target_safe': snap_target_safe,
            'future': fut,
            'sync_result': sync_res,
            'fallback_t_h_abs': None if fallback_win is None else float(t_base + fallback_win[0]),
            'retried_decel': False,
        }
        return True

    def try_commit_handover(self, now, live_grid, live_pos, live_yaw, max_vel,
                            *, target_hint=None, target_token=None, inputs_healthy=True,
                            speed_scale=1.0, yaw_tracking_healthy=True):
        """Atomic 9-gate C2 handover commit; rehydrates trajectory onto LIVE grid."""
        cand = self.pending_handover
        if cand is None:
            return None
        fut = cand.get('future')
        done = True if fut is None else fut.done()

        # If worker retried at deceleration point t_h2, promote cand before deadline check.
        if done and not cand.get('retried_decel'):
            res = cand.get('sync_result') if fut is None else None
            if fut is not None:
                try:
                    res = fut.result()
                except Exception:
                    res = None
            if isinstance(res, dict) and res.get('retried_decel') and res.get('traj_payload'):
                hw = res['traj_payload'].get('handover_win')
                if hw is not None:
                    t_h2, p_h2, v_h2, a_h2 = hw
                    cand['t_h_rel'] = float(t_h2)
                    cand['t_h_abs'] = float(self.trajectory_started + self.trajectory_time_offset + t_h2)
                    cand['p_h'] = np.asarray(p_h2, dtype=float)
                    cand['v_h'] = np.asarray(v_h2, dtype=float)
                    cand['a_h'] = np.asarray(a_h2, dtype=float)
                    cand['old_tangent'] = math.atan2(cand['v_h'][1], cand['v_h'][0])
                    cand['retried_decel'] = True

        if now < cand['t_h_abs']:
            if (done and cand.get('source') == 'corridor_detour'
                    and int(live_grid.version) > int(cand.get('last_checked_map_version', cand.get('map_version', -1)))):
                cand['last_checked_map_version'] = int(live_grid.version)
                res_early = cand.get('sync_result') if fut is None else None
                if fut is not None:
                    try:
                        res_early = fut.result()
                    except Exception:
                        res_early = None
                if isinstance(res_early, dict) and res_early.get('status') == 'OK' and res_early.get('traj_payload'):
                    early_traj = hydrate_trajectory(res_early['traj_payload'], live_grid)
                    if not early_traj.remaining_safe(0.0):
                        self.pending_handover = None
                        rem_s = max(0.0, float(self.trajectory.duration) - self.logical_elapsed(now)) if self.trajectory is not None else 0.0
                        self._record_fallback(
                            'HANDOVER_MAP_UNSAFE', cand,
                            early_check=True,
                            remaining_s=round(rem_s, 2),
                        )
                        return None
            return None

        # Wait up to fallback_t_h_abs if worker is still computing decel retry.
        fb_t = cand.get('fallback_t_h_abs')
        if not done and fb_t is not None and now < fb_t:
            return None

        self.pending_handover = None
        late_s = float(now - cand['t_h_abs'])
        rem_s = max(0.0, float(self.trajectory.duration) - self.logical_elapsed(now)) if self.trajectory is not None else 0.0
        retry_cooldown = float(self.cfg.get('handover_retry_cooldown_s', 0.30))

        def _fail(reason_code, cooldown_s=None, **extra):
            cd = retry_cooldown if cooldown_s is None else float(cooldown_s)
            self._next_handover_retry_t = max(float(self._next_handover_retry_t), float(now) + cd)
            self._record_fallback(reason_code, cand, **extra)
            return None

        def _schedule_speed_scaled_retry():
            if cand.get('source') == 'corridor_detour':
                return False
            tid = cand.get('old_traj_id')
            if self._speed_scaled_retry_traj_id != tid:
                self._speed_scaled_retry_traj_id = tid
                self._speed_scaled_retry_count = 0
            if self._speed_scaled_retry_count < 1:
                self._speed_scaled_retry_count += 1
                self.handover_attempted_traj_id = None
                return True
            return False

        if not done:
            if fut is not None:
                fut.cancel()
                if not fut.done():
                    self._draining_future = fut
            retried = _schedule_speed_scaled_retry() if float(speed_scale) < 0.98 else False
            return _fail(
                'HANDOVER_NOT_READY',
                late_ms=round(late_s * 1000.0, 2),
                speed_scale=round(float(speed_scale), 3),
                retry_scheduled=retried,
            )

        try:
            res = cand['sync_result'] if fut is None else fut.result()
        except Exception as exc:
            return _fail('HANDOVER_BUILD_FAILED', error=str(exc), remaining_s=round(rem_s, 2))

        if not isinstance(res, dict) or res.get('status') != 'OK' or not res.get('traj_payload'):
            b_status = res.get('status') if isinstance(res, dict) else 'ERR'
            b_ms = round(float(res.get('build_ms', 0.0)), 2) if isinstance(res, dict) else 0.0
            p_meta = res.get('plan_meta') if isinstance(res, dict) else None
            p_reason = (p_meta or {}).get('reason', '') if isinstance(p_meta, dict) else ''
            if b_status == 'EMPTY_ROUTE':
                fb_code = 'HANDOVER_ROUTE_EXHAUSTED' if cand.get('source') == 'route_continuation' else 'HANDOVER_EMPTY_ROUTE'
                cd = 0.80 if p_reason == 'SEARCH_EXHAUSTED' else retry_cooldown
                return _fail(
                    fb_code,
                    cooldown_s=cd,
                    plan_reason=p_reason,
                    remaining_s=round(rem_s, 2),
                    build_ms=b_ms,
                )
            if cand.get('source') == 'route_continuation':
                # Drop stale tail immediately on build failure so the next retry replans fresh.
                self.route = []
            return _fail(
                'HANDOVER_BUILD_FAILED',
                build_status=b_status,
                plan_reason=p_reason,
                remaining_s=round(rem_s, 2),
                build_ms=b_ms,
            )

        # Fix-8: Rehydrate lightweight SmoothTrajectory bound directly to LIVE grid.
        new_traj = hydrate_trajectory(res['traj_payload'], live_grid)

        # Gate 1: timing lateness
        max_late = float(self.cfg.get('handover_max_late_s', 0.08))
        if late_s < 0.0 or late_s > max_late or late_s >= new_traj.duration - 0.1:
            return _fail('HANDOVER_LATE', late_ms=round(late_s * 1000.0, 2))

        # Gate 2: epoch & active trajectory identity
        if self.trajectory is None or self.trajectory_id != cand['old_traj_id'] or cand['epoch'] != self.plan_epoch:
            return _fail('HANDOVER_STATE_MISMATCH')

        # Gate 3: target consistency
        has_target = target_hint is not None
        t_xy = None if not has_target else np.asarray(target_hint, dtype=float)[:2]
        prior_t = cand.get('target_hint')
        shift_tol = float(self.cfg.get('handover_target_shift_m', 0.20))
        if (has_target != cand['had_candidate']
                or target_token != cand['target_token']
                or ((prior_t is None) != (t_xy is None))
                or (prior_t is not None and float(np.linalg.norm(prior_t - t_xy)) > shift_tol)):
            return _fail('HANDOVER_TARGET_CHANGED', remaining_s=round(rem_s, 2))

        # Gate 4: live input health & command-space C2 continuity (no commit while soft-slowdown active)
        if not inputs_healthy:
            return _fail('HANDOVER_INPUT_STALE')
        if float(speed_scale) < 0.98:
            retried = _schedule_speed_scaled_retry()
            return _fail(
                'HANDOVER_SPEED_SCALED',
                cooldown_s=(0.0 if retried else retry_cooldown),
                speed_scale=round(float(speed_scale), 3),
                remaining_s=round(rem_s, 2),
                retry_scheduled=retried,
            )

        # Gate 5: live tracking error (sampled on unified logical clock)
        tier = resolve_speed_tier(max_vel, self.cfg)
        p_old, _, _ = self.trajectory.sample(self.logical_elapsed(now))
        track_err = float(np.linalg.norm(p_old[:2] - np.asarray(live_pos, dtype=float)[:2]))
        if track_err >= tier['handover_max_track_err_m']:
            return _fail('HANDOVER_TRACK_ERR', track_err_m=round(track_err, 3), remaining_s=round(rem_s, 2))

        # Gate 6: LIVE map safety certificate on rehydrated trajectory
        if not new_traj.remaining_safe(0.0):
            return _fail('HANDOVER_MAP_UNSAFE', remaining_s=round(rem_s, 2))

        # Gate 7: C2 continuity verification at t_h
        p_old_h, v_old_h, a_old_h = self.trajectory.sample(cand['t_h_rel'])
        p_new_0, v_new_0, a_new_0 = new_traj.sample(0.0)
        dp = float(np.linalg.norm(p_new_0[:2] - p_old_h[:2]))
        dv = float(np.linalg.norm(v_new_0[:2] - v_old_h[:2]))
        da = float(np.linalg.norm(a_new_0[:2] - a_old_h[:2]))
        if dp > 1e-3 or dv > 1e-3 or da > 1e-2:
            return _fail('HANDOVER_DISCONTINUOUS', dp=dp, dv=dv, da=da)

        yaw_errors = None
        old_yaw = getattr(self.trajectory, 'yaw_trajectory', None)
        new_yaw = getattr(new_traj, 'yaw_trajectory', None)
        if self.cfg.get('yaw_planner', {}).get('enabled', False):
            if old_yaw is None or new_yaw is None or not yaw_tracking_healthy:
                return _fail('HANDOVER_YAW_STATE_MISMATCH')
            yaw_errors = yaw_join_errors(old_yaw, cand['t_h_rel'], new_yaw)
            if yaw_errors[0] > 1e-3 or yaw_errors[1] > 1e-3 or yaw_errors[2] > 1e-2:
                return _fail('HANDOVER_YAW_DISCONTINUOUS', yaw_errors=yaw_errors)
            rate, acceleration = new_yaw.bounds()
            yaw_cfg = self.cfg['yaw_planner']
            if rate > float(yaw_cfg.get('max_rate_rad_s', 0.65)) + 1e-6 or acceleration > float(yaw_cfg.get('max_acc_rad_s2', 0.8)) + 1e-6:
                return _fail('HANDOVER_YAW_LIMIT')

        # Gate 8: speed-graded heading & yaw alignment (decoupled by default for hull-certified B-spline)
        decouple_heading = bool(self.cfg.get('handover_decouple_heading_gate', True))
        if not (decouple_heading and getattr(new_traj, 'trajectory_type', None) == 'bspline'):
            _, v_look, _ = new_traj.sample(min(new_traj.duration, 0.6))
            if float(np.linalg.norm(v_look[:2])) > 0.015:
                new_yaw = math.atan2(v_look[1], v_look[0])
                max_h, max_yaw_h = self.heading_limits(new_traj, cand)
                if (abs(wrap(new_yaw - cand['old_tangent'])) > max_h
                        or abs(wrap(new_yaw - float(live_yaw))) > max_yaw_h):
                    return _fail('HANDOVER_HEADING_MISMATCH', remaining_s=round(rem_s, 2))

        # Gate 9: commit!
        self.trajectory_seq += 1
        self.trajectory = new_traj
        self.trajectory_id = self.trajectory_seq
        self.trajectory_started = float(cand['t_h_abs'])
        self.trajectory_time_offset = 0.0
        self.route = list(res.get('route_tail') or [])
        self.handover_attempted_traj_id = None
        self.preplan_attempted_traj_id = None
        self._next_handover_retry_t = 0.0
        self._speed_scaled_retry_traj_id = self.trajectory_id
        self._speed_scaled_retry_count = 0
        self._detour_traj_id = self.trajectory_id
        self._detour_pending_map_ver = None
        self._detour_submitted_map_ver = None
        self._detour_attempts_on_traj = 0
        self._no_window_logged_key = None
        self.handover_stats['committed'] += 1
        if cand.get('source') == 'corridor_detour':
            self.corridor_detour_stats['committed'] += 1
        if (isinstance(res.get('plan_meta'), dict)
                and res['plan_meta'].get('target_approach')
                and hasattr(live_grid, 'record_target_approach_entry')):
            live_grid.record_target_approach_entry(res['plan_meta']['target_approach'])
        if isinstance(res.get('plan_meta'), dict):
            self.last_policy_status = dict(res['plan_meta'].get('policy_status', self.last_policy_status))
        if res.get('build_ms') is not None:
            self.last_plan_ms = float(res['build_ms'])
            self.plan_ms_history.append(self.last_plan_ms)
        info = {
            'new_traj_id': self.trajectory_id,
            'old_traj_id': cand['old_traj_id'],
            'source': cand['source'],
            'late_ms': round(late_s * 1000.0, 2),
            'yaw_errors': yaw_errors,
            'dp': dp,
            'dv': dv,
            'da': da,
            'retried_decel': bool(cand.get('retried_decel')),
            'plan_meta': res.get('plan_meta'),
            'build_ms': round(float(res.get('build_ms', 0.0)), 2),
        }
        self.handover_stats['last'] = info
        return info
