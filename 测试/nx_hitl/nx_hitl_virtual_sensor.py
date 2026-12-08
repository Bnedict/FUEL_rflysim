#!/usr/bin/env python3
"""NX HITL virtual depth + front/down preview camera driven by REAL PX4/MAVROS odom.

Reuses 1.软件在环's DepthRenderer + virtual obstacle room so the real PX4 flight controller
(running HITL with Windows CopterSim/RflySim3D) feeds live pose into NX, while NX renders:
- /nav/odom, /nav/camera_pose, /nav/depth (16UC1) for C++ ego_planner_node
- /nav/cam_front_jpeg (CompressedImage): real-time colorized front depth preview
- /nav/cam_down_jpeg  (CompressedImage): real-time downward camera view of virtual floor/obstacles/target
"""
import array
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

_HERE = Path(__file__).resolve().parent
_DEV_ROOT = _HERE.parents[2]
_SIL_CORE_PY = _DEV_ROOT / '1.软件在环' / '程序文件' / 'core' / 'core.py'
_spec = importlib.util.spec_from_file_location('sil_core_mod', str(_SIL_CORE_PY))
_sil_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sil_core)
DepthRenderer = _sil_core.DepthRenderer
clearance = _sil_core.clearance
quaternion = _sil_core.quaternion


def _quat_to_rot(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        return np.eye(3, dtype=float)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def _rot_to_yaw(R):
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


class NxHitlVirtualSensor(Node):
    def __init__(self):
        cv2.setNumThreads(1)
        super().__init__('nx_hitl_virtual_sensor')

        cfg_path = Path(os.environ.get('HITL_SCENE_CFG', str(_DEV_ROOT / '1.软件在环' / '配置.json')))
        self.cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
        self.cam_cfg = copy.deepcopy(self.cfg['camera'])
        self.boxes = copy.deepcopy(self.cfg['scene']['boxes'])
        self.room_min = list(self.cfg['scene']['room_min'])
        self.room_max = list(self.cfg['scene']['room_max'])
        self.target = copy.deepcopy(self.cfg['scene'].get('target', {}))

        # Shift virtual room so CopterSim's (0, 0) spawn matches 1.软件在环's clear start point
        if os.environ.get('HITL_SHIFT_TO_START', 'true').strip().lower() not in ('0', 'false', 'no'):
            st = self.cfg.get('flight', {}).get('start', [0.0, 0.0])
            sx, sy = -float(st[0]), -float(st[1])
            self.room_min[0] += sx
            self.room_min[1] += sy
            self.room_max[0] += sx
            self.room_max[1] += sy
            for b in self.boxes:
                b['center'][0] += sx
                b['center'][1] += sy
            if isinstance(self.target, dict) and 'center' in self.target:
                self.target['center'][0] += sx
                self.target['center'][1] += sy

        self.body_radius = float(os.environ.get('HITL_BODY_RADIUS', '0.20'))
        self.fps = float(os.environ.get('HITL_CAM_FPS', str(self.cam_cfg.get('fps', 8))))
        self.renderer = DepthRenderer(self.cam_cfg, int(self.cfg.get('localization', {}).get('seed', 7)))

        self.lock = threading.RLock()
        self.z0 = None
        self.last_p = None
        self.last_v = np.zeros(3, dtype=float)
        self.last_R = np.eye(3, dtype=float)
        self.last_odom_wall = 0.0
        self.odom_count = 0
        self.depth_count = 0
        self.collisions = 0
        self.min_clearance = 999.0

        self.odom_pub = self.create_publisher(Odometry, '/nav/odom', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/nav/camera_pose', 10)
        self.depth_pub = self.create_publisher(Image, '/nav/depth', 10)
        self.status_pub = self.create_publisher(String, '/nav/scene_status', 10)
        self.target_det_pub = self.create_publisher(String, '/nav/target_det', 10)
        qos_img = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.front_jpeg_pub = self.create_publisher(CompressedImage, '/nav/cam_front_jpeg', qos_img)
        self.down_jpeg_pub = self.create_publisher(CompressedImage, '/nav/cam_down_jpeg', qos_img)

        odom_topic = os.environ.get('HITL_ODOM_TOPIC', '/mavros/local_position/odom')
        self.create_subscription(
            Odometry,
            odom_topic,
            self._on_mavros_odom,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.create_timer(1.0 / max(1.0, self.fps), self._render_tick)
        self.create_timer(1.0, self._report_tick)

        c0_clr = clearance(
            np.array([0.0, 0.0, 1.0]), self.boxes, self.room_min, self.room_max, self.body_radius
        )
        self.get_logger().info(
            f'NxHitlVirtualSensor ready: odom={odom_topic} fps={self.fps} '
            f'cam={self.cam_cfg["width"]}x{self.cam_cfg["height"]} boxes={len(self.boxes)} '
            f'origin_clr={c0_clr:.2f}m'
        )

    def _on_mavros_odom(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        vel = msg.twist.twist.linear
        R = _quat_to_rot(ori.x, ori.y, ori.z, ori.w)

        with self.lock:
            if self.z0 is None:
                self.z0 = float(pos.z)
            p = np.array([float(pos.x), float(pos.y), float(pos.z) - self.z0], dtype=float)
            v = np.array([float(vel.x), float(vel.y), float(vel.z)], dtype=float)
            self.last_p = p
            self.last_v = v
            self.last_R = R
            self.last_odom_wall = time.monotonic()
            self.odom_count += 1
            if p[2] > 0.35:
                d = clearance(p, self.boxes, self.room_min, self.room_max, self.body_radius)
                self.min_clearance = min(self.min_clearance, float(d))
                if d <= 0.0:
                    self.collisions += 1

        try:
            stamp = self.get_clock().now().to_msg()
            od = Odometry()
            od.header.stamp = stamp
            od.header.frame_id = 'world'
            od.child_frame_id = 'body_flu'
            od.pose.pose.position.x = float(p[0])
            od.pose.pose.position.y = float(p[1])
            od.pose.pose.position.z = float(p[2])
            od.pose.pose.orientation = ori
            od.twist.twist.linear = vel
            self.odom_pub.publish(od)
        except Exception:
            pass

    def _render_down_preview(self, p, yaw):
        """Render synthetic downward-facing camera frame (320x240 BGR) aligned with body heading."""
        W, H = 320, 240
        img = np.full((H, W, 3), (38, 44, 54), dtype=np.uint8)
        alt = max(0.35, float(p[2]))
        # Downward camera ~70 deg HFOV -> ground footprint width = 2 * alt * tan(35 deg)
        view_w = 2.0 * alt * math.tan(math.radians(38.0))
        ppm = W / max(0.4, view_w)  # pixels per meter
        c, s = math.cos(-yaw), math.sin(-yaw)

        def world_to_px(wx, wy):
            dx, dy = wx - float(p[0]), wy - float(p[1])
            # Body FLU: forward (+x_b) -> image UP (-v); left (+y_b) -> image LEFT (-u)
            xb = c * dx - s * dy
            yb = s * dx + c * dy
            u = int(round(W * 0.5 - yb * ppm))
            v = int(round(H * 0.5 - xb * ppm))
            return (u, v)

        # Draw 0.5 m floor tile grid
        gx0 = math.floor((p[0] - view_w) * 2.0) / 2.0
        gx1 = math.ceil((p[0] + view_w) * 2.0) / 2.0
        gy0 = math.floor((p[1] - view_w) * 2.0) / 2.0
        gy1 = math.ceil((p[1] + view_w) * 2.0) / 2.0
        x = gx0
        while x <= gx1 + 1e-6:
            cv2.line(img, world_to_px(x, gy0), world_to_px(x, gy1), (55, 65, 81), 1)
            x += 0.5
        y = gy0
        while y <= gy1 + 1e-6:
            cv2.line(img, world_to_px(gx0, y), world_to_px(gx1, y), (55, 65, 81), 1)
            y += 0.5

        # Draw virtual obstacle boxes
        for b in self.boxes:
            cx, cy = float(b['center'][0]), float(b['center'][1])
            hx, hy = float(b['size'][0]) * 0.5, float(b['size'][1]) * 0.5
            pts = np.array([
                world_to_px(cx - hx, cy - hy),
                world_to_px(cx + hx, cy - hy),
                world_to_px(cx + hx, cy + hy),
                world_to_px(cx - hx, cy + hy),
            ], dtype=np.int32)
            cv2.fillConvexPoly(img, pts, (48, 52, 168))
            cv2.polylines(img, [pts], True, (90, 100, 235), 2)

        # Draw virtual search target if configured
        if isinstance(self.target, dict) and 'center' in self.target:
            tc = self.target['center']
            tp = world_to_px(float(tc[0]), float(tc[1]))
            cv2.circle(img, tp, max(6, int(0.15 * ppm)), (34, 197, 94), -1)
            cv2.putText(img, 'ET10', (tp[0] - 18, tp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Center crosshair + HUD
        cv2.line(img, (W // 2 - 12, H // 2), (W // 2 + 12, H // 2), (200, 220, 255), 1)
        cv2.line(img, (W // 2, H // 2 - 12), (W // 2, H // 2 + 12), (200, 220, 255), 1)
        cv2.putText(
            img,
            f'DOWN CAM  z={p[2]:.2f}m  p=({p[0]:.2f},{p[1]:.2f})',
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1, cv2.LINE_AA,
        )
        return img

    def _line_occluded_by_boxes(self, p0, p1):
        """Check if 2D line segment p0->p1 intersects any virtual obstacle box."""
        p0 = np.asarray(p0, dtype=float)[:2]
        p1 = np.asarray(p1, dtype=float)[:2]
        d = p1 - p0
        for b in self.boxes:
            cx, cy = float(b['center'][0]), float(b['center'][1])
            hx, hy = float(b['size'][0]) * 0.5, float(b['size'][1]) * 0.5
            bmin = np.array([cx - hx, cy - hy])
            bmax = np.array([cx + hx, cy + hy])
            tmin, tmax = 0.0, 1.0
            hit = True
            for i in range(2):
                if abs(d[i]) < 1e-9:
                    if p0[i] < bmin[i] or p0[i] > bmax[i]:
                        hit = False
                        break
                else:
                    t1 = (bmin[i] - p0[i]) / d[i]
                    t2 = (bmax[i] - p0[i]) / d[i]
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        hit = False
                        break
            if hit:
                return True
        return False

    def _compute_target_detection(self, p, yaw):
        """Realistic virtual front/down ET10 detection with FOV + obstacle occlusion."""
        if not (isinstance(self.target, dict) and 'center' in self.target):
            return {'front': False, 'down': False, 'point': None}
        tc = np.asarray(self.target['center'], dtype=float)
        dx, dy = float(tc[0] - p[0]), float(tc[1] - p[1])
        dist_xy = math.hypot(dx, dy)
        alt = max(0.35, float(p[2]))
        # Downward camera footprint (~38 deg half-FOV)
        down_r = alt * math.tan(math.radians(38.0))
        down_seen = bool(p[2] > 0.30 and dist_xy <= down_r)
        # Front camera (~42 deg half-HFOV, range 0.4 ~ 4.2 m, line-of-sight unoccluded)
        ang = math.atan2(dy, dx) - yaw
        ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
        front_seen = bool(
            p[2] > 0.30
            and 0.35 <= dist_xy <= 4.2
            and abs(ang) <= math.radians(42.0)
            and not self._line_occluded_by_boxes(p[:2], tc[:2])
        )
        return {
            'front': front_seen,
            'down': down_seen,
            'dist_xy': round(dist_xy, 3),
            'point': [round(float(tc[0]), 3), round(float(tc[1]), 3), round(float(tc[2]), 3)] if (front_seen or down_seen) else None,
        }

    def _render_tick(self):
        with self.lock:
            if self.last_p is None or time.monotonic() - self.last_odom_wall > 1.0:
                return
            p = self.last_p.copy()
            R = self.last_R.copy()

        data, origin, cam_R = self.renderer.render(p, R, self.boxes, self.room_min, self.room_max)
        try:
            stamp = self.get_clock().now().to_msg()
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = 'world'
            ps.pose.position.x = float(origin[0])
            ps.pose.position.y = float(origin[1])
            ps.pose.position.z = float(origin[2])
            qx, qy, qz, qw = quaternion(cam_R)
            ps.pose.orientation.x = float(qx)
            ps.pose.orientation.y = float(qy)
            ps.pose.orientation.z = float(qz)
            ps.pose.orientation.w = float(qw)

            im = Image()
            im.header.stamp = stamp
            im.header.frame_id = 'camera_depth_optical_frame'
            im.width = int(self.cam_cfg['width'])
            im.height = int(self.cam_cfg['height'])
            im.encoding = '16UC1'
            im.is_bigendian = 0
            im.step = im.width * 2
            im.data = array.array('B', data.tobytes())

            self.pose_pub.publish(ps)
            self.depth_pub.publish(im)
            self.depth_count += 1

            det = self._compute_target_detection(p, _rot_to_yaw(R))
            self.target_det_pub.publish(String(data=json.dumps(det)))

            # Publish preview JPEGs at ~4 Hz (every 2nd depth frame)
            if self.depth_count % 2 == 1:
                far_mm = float(self.cam_cfg.get('far', 5.0)) * 1000.0
                norm = np.clip((data.astype(np.float32) / max(1.0, far_mm)) * 255.0, 0, 255).astype(np.uint8)
                color = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
                color[data == 0] = (15, 23, 42)
                valid = data[data > 0]
                dmin = float(valid.min()) / 1000.0 if valid.size else 0.0
                cv2.putText(
                    color,
                    f'FRONT DEPTH  min={dmin:.2f}m  far={self.cam_cfg["far"]:.1f}m',
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
                )
                ok1, buf1 = cv2.imencode('.jpg', color, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                if ok1:
                    cm1 = CompressedImage()
                    cm1.header.stamp = stamp
                    cm1.format = 'jpeg'
                    cm1.data = array.array('B', buf1.tobytes())
                    self.front_jpeg_pub.publish(cm1)

                down_bgr = self._render_down_preview(p, _rot_to_yaw(R))
                ok2, buf2 = cv2.imencode('.jpg', down_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok2:
                    cm2 = CompressedImage()
                    cm2.header.stamp = stamp
                    cm2.format = 'jpeg'
                    cm2.data = array.array('B', buf2.tobytes())
                    self.down_jpeg_pub.publish(cm2)
        except Exception:
            pass

    def _report_tick(self):
        with self.lock:
            p = self.last_p.tolist() if self.last_p is not None else None
            payload = {
                'odom_count': self.odom_count,
                'depth_count': self.depth_count,
                'p': p,
                'z0': self.z0,
                'collisions': self.collisions,
                'min_clearance': round(self.min_clearance, 4) if self.min_clearance < 900 else None,
            }
        try:
            self.status_pub.publish(String(data=json.dumps(payload)))
        except Exception:
            pass


def main():
    rclpy.init()
    node = NxHitlVirtualSensor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
