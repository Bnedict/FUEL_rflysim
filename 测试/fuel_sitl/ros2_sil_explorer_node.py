#!/usr/bin/env python3
"""ROS 2 Humble SIL pure-exploration controller driven by FUEL SO3 simulator over loopback.

Runs inside j200-ego-sil:humble-v1 alongside map-only C++ ego_planner_node (use_sim_time=False):
- Receives SO3 odom & 16UC1 depth+camera_pose from ros1_fuel_bridge.py via TCP 127.0.0.1:19701
  and republishes /nav/odom, /nav/depth, /nav/camera_pose for C++ ego_planner_node.
- Consumes /nav/navigation_view (BEST_EFFORT) -> ObservedGrid -> RealFlightSilGrid (pure_exploration_mode=True).
- Executes SilHandoverPlanner (spawn ProcessPoolExecutor, B-spline, C2 continuous handover) + Defense-2
  (bspline_cruise_corridor_safe with tangential physical braking line) at 50 Hz.
- Streams 50 Hz (p, v, a, yaw, yaw_dot) commands & 5 Hz RViz trajectory visualization back to
  ros1_fuel_bridge.py via UDP 127.0.0.1:19702.
"""
import array
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Empty, String

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parents[1]
_EXP2 = _PKG_ROOT.parent
_EXP2_RF = _EXP2 / '3.实飞测试'
_EXP1_RF = _EXP2.parent / '实验一视觉下单机自主避障导航/3.实飞测试'
for _p in (_EXP1_RF / '程序文件', _EXP2_RF / '程序文件', _PKG_ROOT / '程序文件'):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

from field_grid import ObservedGrid
from search_heading import heading_reference
from sil_grid_adapter import RealFlightSilGrid
from sil_handover_planner import SilHandoverPlanner, wrap
from sil_realflight_node import PublishJitterTracker, bspline_cruise_corridor_safe


def _quat_to_yaw(qx, qy, qz, qw):
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def _recv_exact(conn, nbytes):
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = conn.recv(nbytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class FuelSilExplorerNode(Node):
    def __init__(self):
        super().__init__('fuel_sil_explorer_node')
        self.host = os.environ.get('BRIDGE_HOST', '127.0.0.1')
        self.tcp_port = int(os.environ.get('BRIDGE_TCP_PORT', '19701'))
        self.udp_port = int(os.environ.get('BRIDGE_UDP_PORT', '19702'))

        self.height = float(os.environ.get('FUEL_HEIGHT', '1.0'))
        self.max_vel = float(os.environ.get('FUEL_MAX_VEL', '0.50'))
        self.max_acc = float(os.environ.get('FUEL_MAX_ACC', '0.55'))
        self.inflation = float(os.environ.get('FUEL_INFLATION', '0.25'))
        self.body_radius = float(os.environ.get('FUEL_BODY_RADIUS', '0.20'))
        self.bounds = [float(x) for x in os.environ.get('FUEL_BOUNDS', '-4.0,-4.0,4.0,4.0').split(',')]
        self.fence = float(os.environ.get('FUEL_FENCE', '5.5'))
        self.resolution = float(os.environ.get('FUEL_RES', '0.05'))
        self.revision = os.environ.get('PHASE2_REVISION', 'fuel_sitl_v1')
        self.duration_s = float(os.environ.get('FUEL_DURATION_S', '60.0'))
        self.summary_path = os.environ.get('FUEL_SUMMARY_PATH', '/tmp/fuel_sitl_summary.json')
        self.summary_archive = os.environ.get('FUEL_SUMMARY_ARCHIVE', '')

        cfg = json.loads((_PKG_ROOT / '配置.json').read_text(encoding='utf-8'))
        self.sil_cfg = dict(cfg['search']['sil_planner'])
        span_xy = min(self.bounds[2] - self.bounds[0], self.bounds[3] - self.bounds[1])
        max_h = 4.5 if self.max_vel >= 0.75 else 3.8
        horizon_m = min(max_h, max(2.5, 0.45 * span_xy))
        global_tour = os.environ.get('FUEL_GLOBAL_TOUR', 'true').strip().lower() not in ('0', 'false', 'no', 'off')
        vp_spacing_env = os.environ.get('FUEL_VIEWPOINT_SPACING', '').strip()
        vp_spacing = float(vp_spacing_env) if vp_spacing_env else (0.75 if self.resolution >= 0.09 else (0.55 if span_xy >= 6.0 else 0.40))
        min_view_gain = float(os.environ.get('FUEL_MIN_VIEW_GAIN', '2.5' if self.resolution >= 0.09 else '4.5'))
        self.sil_cfg.update({
            'planning_mode': 'preplan',
            'trajectory_type': 'bspline',
            'continuous_handover': True,
            'look_while_flying': True,
            'no_directed_scan': True,
            'global_tour': global_tour,
            'viewpoint_spacing_m': vp_spacing,
            'minimum_view_gain': min_view_gain,
            'continuous_horizon_m': horizon_m,
            'resolution': self.resolution,
            'bounds_m': list(self.bounds),
            'pure_exploration_mode': True,
        })

        self.sil_grid = RealFlightSilGrid(self.sil_cfg, height=self.height, body_radius=self.body_radius)
        self.planner = SilHandoverPlanner(self.sil_cfg, use_process_pool=True)
        warm_ok = self.planner.warmup(timeout_s=20.0)
        self.get_logger().info(f'SIL spawn worker warmed={warm_ok} pid={self.planner.worker_pid}')

        self.obs_grid = None
        self.state_lock = threading.RLock()
        self.p = None
        self.v = np.zeros(3, dtype=float)
        self.yaw = 0.0
        self.yaw_ref = 0.0
        self.last_odom_wall = 0.0
        self.odom_count = 0
        self.depth_count = 0
        self.view_count = 0
        self.map_ready_count = 0
        self.stale_view_drops = 0

        self.phase = 'WAIT_ODOM'
        self.scan_origin = None
        self.scan_accum = 0.0
        self.explore_started_wall = None
        self.braking = False
        self.brake_p = None
        self.brake_v = np.zeros(2, dtype=float)
        self.traj_validated_safe_mask = None

        self.handovers = []
        self.max_dp = 0.0
        self.max_dv = 0.0
        self.max_da = 0.0
        self.max_track_err = 0.0
        self.corridor_replans = 0
        self.false_corridor_trips = 0
        self.last_handover_pt = None
        self.last_visit_pos = None
        self.jitter = PublishJitterTracker()
        self.last_log_wall = 0.0
        self.last_vis_wall = 0.0
        self.done_flag = False
        self.done_reason = ''

        # ROS 2 publishers for map-only C++ ego_planner_node
        self.odom_pub = self.create_publisher(Odometry, '/nav/odom', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/nav/camera_pose', 10)
        self.depth_pub = self.create_publisher(Image, '/nav/depth', 10)

        # ROS 2 subscriptions from C++ ego_planner_node
        self.create_subscription(
            String,
            '/nav/navigation_view',
            self._on_view,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.create_subscription(Empty, '/nav/map_ready', self._on_map_ready, 10)

        # UDP sender back to ROS 1 bridge
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_target = (self.host, self.udp_port)

        # TCP server thread accepting ROS 1 sensor stream
        self.running = True
        self.tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.tcp_srv.bind((self.host, self.tcp_port))
        self.tcp_srv.listen(2)
        self.tcp_srv.settimeout(0.5)
        self.tcp_thread = threading.Thread(target=self._tcp_accept_loop, daemon=True)
        self.tcp_thread.start()

        self.ctrl_timer = self.create_timer(0.02, self._control_tick)
        self.plan_timer = self.create_timer(0.20, self._search_tick)
        self.get_logger().info(
            f'FuelSilExplorer ready: bounds={self.bounds}, res={self.resolution}, v={self.max_vel}, a={self.max_acc}, '
            f'h={self.height}, inf={self.inflation}, global_tour={self.sil_cfg["global_tour"]}, '
            f'vp_spacing={self.sil_cfg["viewpoint_spacing_m"]}, min_gain={self.sil_cfg["minimum_view_gain"]}, '
            f'TCP :{self.tcp_port} -> UDP :{self.udp_port}'
        )

    def _now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _tcp_accept_loop(self):
        while self.running:
            try:
                conn, _ = self.tcp_srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(2.0)
            self.get_logger().info('ROS 1 bridge connected on TCP')
            try:
                while self.running:
                    hdr = _recv_exact(conn, 5)
                    if hdr is None:
                        break
                    kind, length = struct.unpack('<BI', hdr)
                    body = _recv_exact(conn, length)
                    if body is None:
                        break
                    if kind == ord('O'):
                        self._handle_odom(body)
                    elif kind == ord('D'):
                        self._handle_depth(body)
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle_odom(self, body):
        if not self.running:
            return
        _, px, py, pz, qx, qy, qz, qw, vx, vy, vz = struct.unpack('<11d', body)
        try:
            stamp = self.get_clock().now().to_msg()
            od = Odometry()
            od.header.stamp = stamp
            od.header.frame_id = 'world'
            od.child_frame_id = 'body_flu'
            od.pose.pose.position.x = px
            od.pose.pose.position.y = py
            od.pose.pose.position.z = pz
            od.pose.pose.orientation.x = qx
            od.pose.pose.orientation.y = qy
            od.pose.pose.orientation.z = qz
            od.pose.pose.orientation.w = qw
            od.twist.twist.linear.x = vx
            od.twist.twist.linear.y = vy
            od.twist.twist.linear.z = vz
            self.odom_pub.publish(od)
        except Exception:
            return

        with self.state_lock:
            self.p = np.array([px, py, pz], dtype=float)
            self.v = np.array([vx, vy, vz], dtype=float)
            self.yaw = _quat_to_yaw(qx, qy, qz, qw)
            self.last_odom_wall = time.monotonic()
            self.odom_count += 1

    def _handle_depth(self, body):
        if not self.running:
            return
        meta_sz = struct.calcsize('<dII7d')
        _, w, h, px, py, pz, qx, qy, qz, qw = struct.unpack('<dII7d', body[:meta_sz])
        raw_depth = body[meta_sz:]
        try:
            stamp = self.get_clock().now().to_msg()
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = 'world'
            ps.pose.position.x = px
            ps.pose.position.y = py
            ps.pose.position.z = pz
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw

            im = Image()
            im.header.stamp = stamp
            im.header.frame_id = 'camera_depth_optical_frame'
            im.width = int(w)
            im.height = int(h)
            im.encoding = '16UC1'
            im.is_bigendian = 0
            im.step = int(w) * 2
            im.data = array.array('B', raw_depth)

            self.pose_pub.publish(ps)
            self.depth_pub.publish(im)
        except Exception:
            return
        with self.state_lock:
            self.depth_count += 1

    def _on_map_ready(self, _msg):
        self.map_ready_count += 1

    def _on_view(self, msg):
        try:
            view = json.loads(msg.data)
            obs = ObservedGrid(view, self.revision, self.height, self.inflation, self._now_sec())
        except (ValueError, TypeError, KeyError):
            self.stale_view_drops += 1
            return
        with self.state_lock:
            self.obs_grid = obs
            self.sil_grid.sync_from_observed_grid(obs)
            self.view_count += 1

    def _send_cmd(self, p_cmd, v_cmd, a_cmd, yaw, yaw_dot=0.0, traj_id=0):
        pkt = {
            'type': 'cmd',
            'p': [float(p_cmd[0]), float(p_cmd[1]), float(p_cmd[2])],
            'v': [float(v_cmd[0]), float(v_cmd[1]), float(v_cmd[2])],
            'a': [float(a_cmd[0]), float(a_cmd[1]), float(a_cmd[2])],
            'yaw': float(yaw),
            'yaw_dot': float(yaw_dot),
            'traj_id': int(traj_id),
        }
        try:
            self.udp_sock.sendto(json.dumps(pkt).encode('utf-8'), self.udp_target)
        except OSError:
            pass
        self.jitter.mark()

    def _send_vis(self):
        traj = self.planner.trajectory
        pts = []
        if traj is not None and traj.duration > 0.0:
            n_samp = max(10, min(60, int(traj.duration / 0.1)))
            for k in range(n_samp + 1):
                t = traj.duration * k / float(n_samp)
                p_s, _, _ = traj.sample(t)
                pts.append([round(float(p_s[0]), 3), round(float(p_s[1]), 3), round(self.height, 3)])
        pkt = {
            'type': 'vis',
            'traj_pts': pts,
            'handover_pt': self.last_handover_pt,
        }
        try:
            self.udp_sock.sendto(json.dumps(pkt).encode('utf-8'), self.udp_target)
        except OSError:
            pass

    def _control_tick(self):
        if self.done_flag:
            return
        now = self._now_sec()
        wall = time.monotonic()

        with self.state_lock:
            if self.p is None or wall - self.last_odom_wall > 1.0:
                return
            p = self.p.copy()
            v = self.v.copy()
            yaw = float(self.yaw)

            if self.phase == 'WAIT_ODOM':
                self.scan_origin = np.array([p[0], p[1], self.height], dtype=float)
                self.yaw_ref = yaw
                self.phase = 'INITIAL_SCAN'
                self.get_logger().info(f'Entered INITIAL_SCAN at {self.scan_origin.round(2).tolist()}')

            if self.phase == 'INITIAL_SCAN':
                # Smooth 360-deg hover scan to clear start surroundings in EGO 3D map
                yaw_rate = 0.75
                self.yaw_ref = wrap(self.yaw_ref + yaw_rate * 0.02)
                self.scan_accum += yaw_rate * 0.02
                self._send_cmd(self.scan_origin, np.zeros(3), np.zeros(3), self.yaw_ref, yaw_rate, 0)
                c0 = self.sil_grid.cell(p[:2])
                safe_cnt = int(self.sil_grid.safe().sum())
                if wall - self.last_log_wall >= 2.0:
                    self.last_log_wall = wall
                    free_pct = 100.0 * float((self.sil_grid.g == 0).sum()) / max(1, self.sil_grid.g.size)
                    occ_pct = 100.0 * float((self.sil_grid.g == 1).sum()) / max(1, self.sil_grid.g.size)
                    c0_ok = bool(self.sil_grid.inside(c0) and self.sil_grid.safe()[c0])
                    self.get_logger().info(
                        f'[INITIAL_SCAN] scan={math.degrees(self.scan_accum):.0f}deg depth={self.depth_count} '
                        f'views={self.view_count} free={free_pct:.1f}% occ={occ_pct:.1f}% safe={safe_cnt} c0_safe={c0_ok}'
                    )
                if (self.obs_grid is not None and safe_cnt >= 60 and self.scan_accum >= 2.0 * math.pi
                        and self.sil_grid.inside(c0)
                        and (self.sil_grid.safe()[c0] or self.sil_grid.nearest_safe(p[:2], 0.15, obs_grid=self.obs_grid) is not None)):
                    self.phase = 'EXPLORING'
                    self.explore_started_wall = wall
                    self.get_logger().info(f'INITIAL_SCAN done (safe_cells={safe_cnt}), starting EXPLORING')
                return

            # Check configured time limit
            if self.duration_s > 0.0 and self.explore_started_wall is not None:
                if wall - self.explore_started_wall >= self.duration_s:
                    self._finish('DURATION_REACHED')
                    return

            if self.braking:
                dt = 0.02
                spd = float(np.linalg.norm(self.brake_v))
                if spd <= self.max_acc * dt + 1e-3:
                    self.brake_v[:] = 0.0
                    self.braking = False
                else:
                    self.brake_v = self.brake_v * max(0.0, spd - self.max_acc * dt) / spd
                self.brake_p[:2] = self.brake_p[:2] + self.brake_v * dt
                self._send_cmd(self.brake_p, np.array([self.brake_v[0], self.brake_v[1], 0.0]), np.zeros(3), self.yaw_ref, 0.0, 0)
                return

            # Mark visited footprint continuously during cruise (every 0.40 m)
            if self.last_visit_pos is None or float(np.linalg.norm(p[:2] - self.last_visit_pos)) >= 0.40:
                self.sil_grid.visit(p)
                self.last_visit_pos = p[:2].copy()

            # Poll async route plan at 50 Hz and submit immediately when idle to eliminate dead wait
            if self.planner.trajectory is None:
                polled = self.planner.poll_route_plan()
                if polled is not None:
                    res, _ = polled
                    route = res.get('route') or []
                    if route:
                        traj, tail = self.planner.build_start_trajectory(
                            self.sil_grid, p, route, self.height, self.max_vel, self.max_acc,
                            start_yaw=yaw, target_yaw=res.get('selected_yaw'),
                        )
                        if traj is not None:
                            self.planner.start_trajectory(traj, now, tail)
                            self.traj_validated_safe_mask = self.sil_grid.safe().copy()
                            self.get_logger().info(
                                f'Started B-spline traj #{self.planner.trajectory_id} dur={traj.duration:.2f}s '
                                f'end={traj.end[:2].round(2).tolist()} route_len={len(route)}'
                            )
                    elif len(self.handovers) >= 1:
                        self._finish('EXPLORATION_COMPLETE')
                        return
                if self.planner.trajectory is None:
                    self._submit_idle_route(p, yaw)

            if self.planner.trajectory is not None:
                committed = self.planner.try_commit_handover(
                    now, self.sil_grid, p, yaw, self.max_vel, inputs_healthy=(self.obs_grid is not None),
                )
                if committed is not None:
                    self.handovers.append(committed)
                    self.max_dp = max(self.max_dp, float(committed['dp']))
                    self.max_dv = max(self.max_dv, float(committed['dv']))
                    self.max_da = max(self.max_da, float(committed['da']))
                    self.last_handover_pt = [round(float(p[0]), 3), round(float(p[1]), 3), round(self.height, 3)]
                    self.traj_validated_safe_mask = self.sil_grid.safe().copy()
                    self.get_logger().info(
                        f'C2 HANDOVER #{len(self.handovers)} src={committed["source"]} '
                        f'dp={committed["dp"]:.2e} dv={committed["dv"]:.2e} da={committed["da"]:.2e} '
                        f'build={committed["build_ms"]:.1f}ms'
                    )

                traj = self.planner.trajectory
                elapsed = max(0.0, now - self.planner.trajectory_started)
                p_ref, v_ref, a_ref = traj.sample(min(elapsed, traj.duration))
                p_cmd = np.array([float(p_ref[0]), float(p_ref[1]), self.height], dtype=float)
                v_cmd = np.array([float(v_ref[0]), float(v_ref[1]), 0.0], dtype=float)
                a_cmd = np.array([float(a_ref[0]), float(a_ref[1]), 0.0], dtype=float)
                terr = float(np.linalg.norm(p_cmd[:2] - p[:2]))
                self.max_track_err = max(self.max_track_err, terr)

                ok_corr, corr_reason = bspline_cruise_corridor_safe(
                    self.obs_grid, self.sil_grid, traj, elapsed, p, p_cmd, v,
                    self.max_acc, self.bounds, self.fence,
                    reaction_s=float(self.sil_cfg.get('braking_reaction_s', 0.10)),
                )
                if not ok_corr:
                    live_safe = self.sil_grid.safe()
                    shrank = (
                        self.traj_validated_safe_mask is not None
                        and bool(np.any(self.traj_validated_safe_mask & (~live_safe)))
                    )
                    if corr_reason == 'SPLINE_REMAINING_UNSAFE' and shrank:
                        self.corridor_replans += 1
                    else:
                        self.false_corridor_trips += 1
                        self.get_logger().warn(f'Defense-2 brake: reason={corr_reason} shrank={shrank} p={p[:2].round(2).tolist()}')
                    self.planner.clear_motion('CORRIDOR_' + corr_reason)
                    self.braking = True
                    self.brake_p = np.array([p[0], p[1], self.height], dtype=float)
                    self.brake_v = v[:2].copy()
                    self._send_cmd(self.brake_p, np.array([self.brake_v[0], self.brake_v[1], 0.0]), np.zeros(3), self.yaw_ref, 0.0, 0)
                    return

                spd_ref = float(np.linalg.norm(v_cmd[:2]))
                wanted_yaw = math.atan2(v_cmd[1], v_cmd[0]) if spd_ref > 0.035 else self.yaw_ref
                next_yaw = heading_reference(yaw, wanted_yaw, self.yaw_ref, 0.02, 0.0, rate=0.75, lead=0.25)
                yaw_dot = wrap(next_yaw - self.yaw_ref) / 0.02
                self.yaw_ref = next_yaw
                self._send_cmd(p_cmd, v_cmd, a_cmd, self.yaw_ref, yaw_dot, self.planner.trajectory_id or 1)

                if elapsed >= traj.duration and float(np.linalg.norm(p[:2] - traj.end[:2])) <= 0.18:
                    self.sil_grid.visit(p)
                    self.planner.trajectory = None
                    self.planner.trajectory_id = None
                    self.traj_validated_safe_mask = None
                    self._submit_idle_route(p, yaw)
            else:
                hold = np.array([p[0], p[1], self.height], dtype=float)
                self._send_cmd(hold, np.zeros(3), np.zeros(3), self.yaw_ref, 0.0, 0)

            if wall - self.last_vis_wall >= 0.2:
                self.last_vis_wall = wall
                self._send_vis()

            if wall - self.last_log_wall >= 2.0:
                self.last_log_wall = wall
                free_pct = 100.0 * float((self.sil_grid.g == 0).sum()) / max(1, self.sil_grid.g.size)
                occ_pct = 100.0 * float((self.sil_grid.g == 1).sum()) / max(1, self.sil_grid.g.size)
                js = self.jitter.summary()
                self.get_logger().info(
                    f'[{self.phase}] p=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) |v|={np.linalg.norm(v[:2]):.2f} '
                    f'free={free_pct:.1f}% occ={occ_pct:.1f}% HO={len(self.handovers)} '
                    f'views={self.view_count} err_max={self.max_track_err:.3f}m '
                    f'jit_p99={js.get("p99_ms")}'
                )

    def _submit_idle_route(self, p, yaw):
        if self.obs_grid is None or self.planner.worker_busy():
            return False
        start_pt = p[:2].copy()
        c0 = self.sil_grid.cell(start_pt)
        if not (self.sil_grid.inside(c0) and self.sil_grid.safe()[c0]):
            esc = self.sil_grid.nearest_safe(start_pt, max_dist=0.15, obs_grid=self.obs_grid)
            if esc is not None:
                start_pt = esc
        return bool(self.planner.submit_route_plan(self.sil_grid, start_pt, None, heading_hint=yaw))

    def _search_tick(self):
        if self.done_flag or self.phase != 'EXPLORING' or self.braking:
            return
        now = self._now_sec()
        with self.state_lock:
            if self.p is None or self.obs_grid is None:
                return
            p = self.p.copy()
            yaw = float(self.yaw)

            polled = self.planner.poll_route_plan()
            if polled is not None and self.planner.trajectory is None:
                res, _ = polled
                route = res.get('route') or []
                if route:
                    traj, tail = self.planner.build_start_trajectory(
                        self.sil_grid, p, route, self.height, self.max_vel, self.max_acc,
                        start_yaw=yaw, target_yaw=res.get('selected_yaw'),
                    )
                    if traj is not None:
                        self.planner.start_trajectory(traj, now, tail)
                        self.traj_validated_safe_mask = self.sil_grid.safe().copy()
                        self.get_logger().info(
                            f'Started B-spline traj #{self.planner.trajectory_id} dur={traj.duration:.2f}s '
                            f'end={traj.end[:2].round(2).tolist()} route_len={len(route)}'
                        )
                    else:
                        self.get_logger().warn(
                            f'build_start_trajectory returned None: p={p[:2].round(2).tolist()} '
                            f'route0={route[0]} reason={res.get("reason")}'
                        )
                else:
                    if not hasattr(self, '_empty_plan_logs'):
                        self._empty_plan_logs = 0
                    if self._empty_plan_logs < 3:
                        self._empty_plan_logs += 1
                        c_dbg = self.sil_grid.cell(p[:2])
                        par_dbg, safe_dbg = self.sil_grid.routes(p[:2])
                        cx, cy = c_dbg
                        patch = []
                        for dy in range(-4, 5):
                            row = []
                            for dx in range(-4, 5):
                                cc = (cx + dx, cy + dy)
                                if not self.sil_grid.inside(cc):
                                    row.append('X')
                                elif safe_dbg[cc]:
                                    row.append('S')
                                elif self.sil_grid.g[cc] == 0:
                                    row.append('.')
                                elif self.sil_grid.g[cc] == 1:
                                    row.append('#')
                                else:
                                    row.append('?')
                            patch.append(''.join(row))
                        self.get_logger().warn(
                            f'Empty route plan: reason={res.get("reason")} elapsed={res.get("elapsed_ms", 0):.1f}ms '
                            f'p={p[:2].round(2).tolist()} c0_safe={bool(self.sil_grid.inside(c_dbg) and safe_dbg[c_dbg])} '
                            f'safe_cnt={int(safe_dbg.sum())} reachable={len(par_dbg)} patch={"|".join(patch)}'
                        )
                    if len(self.handovers) >= 1:
                        self._finish('EXPLORATION_COMPLETE')
                        return

            if self.planner.trajectory is not None:
                self.planner.maybe_submit_handover(
                    now, self.sil_grid, p, yaw, self.height, self.max_vel, self.max_acc,
                )
            else:
                self._submit_idle_route(p, yaw)

    def _finish(self, reason):
        if self.done_flag:
            return
        self.done_flag = True
        self.done_reason = reason
        elapsed = (time.monotonic() - self.explore_started_wall) if self.explore_started_wall else 0.0
        p95_ms = float(np.percentile(list(self.planner.plan_ms_history), 95)) if self.planner.plan_ms_history else 0.0
        known_pct = 100.0 * float((self.sil_grid.g != -1).sum()) / max(1, self.sil_grid.g.size)
        free_pct = 100.0 * float((self.sil_grid.g == 0).sum()) / max(1, self.sil_grid.g.size)
        summary = {
            'reason': reason,
            'elapsed_explore_s': round(elapsed, 2),
            'bounds_m': self.bounds,
            'resolution': self.resolution,
            'max_vel': self.max_vel,
            'max_acc': self.max_acc,
            'inflation': self.inflation,
            'global_tour': bool(self.sil_cfg.get('global_tour', False)),
            'viewpoint_spacing_m': float(self.sil_cfg.get('viewpoint_spacing_m', 0.4)),
            'minimum_view_gain': float(self.sil_cfg.get('minimum_view_gain', 2.5)),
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
            'stale_view_drops': self.stale_view_drops,
            'map_ready_count': self.map_ready_count,
            'corridor_replans': self.corridor_replans,
            'false_corridor_trips': self.false_corridor_trips,
            'publish_jitter': self.jitter.summary(),
        }
        payload = json.dumps(summary, ensure_ascii=False, indent=2)
        print('FUEL_SITL_SUMMARY ' + json.dumps(summary, ensure_ascii=False), flush=True)
        for out_path in (self.summary_path, self.summary_archive):
            if not out_path:
                continue
            try:
                p_out = Path(out_path)
                p_out.parent.mkdir(parents=True, exist_ok=True)
                p_out.write_text(payload, encoding='utf-8')
            except OSError:
                pass

    def shutdown(self):
        self.running = False
        self.planner.shutdown()
        try:
            self.tcp_srv.close()
        except OSError:
            pass
        try:
            self.udp_sock.close()
        except OSError:
            pass


def main():
    rclpy.init()
    node = FuelSilExplorerNode()
    try:
        while rclpy.ok() and not node.done_flag:
            rclpy.spin_once(node, timeout_sec=0.02)
    except KeyboardInterrupt:
        node._finish('INTERRUPTED')
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
