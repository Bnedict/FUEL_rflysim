#!/usr/bin/env python3
"""ROS 1 Noetic bridge connecting FUEL SO3 simulator + pcl_render_node to ROS 2 SIL explorer.

- Forwards /state_ukf/odom (50 Hz) and paired (/pcl_render_node/depth + /pcl_render_node/sensor_pose)
  converted from 32FC1 meters to 16UC1 millimeters over loopback TCP (127.0.0.1:19701).
- Receives 50 Hz PositionCommand JSON over loopback UDP (127.0.0.1:19702) and publishes to
  /planning/pos_cmd (quadrotor_msgs/PositionCommand) to drive so3_control.
- Publishes active B-spline path, executed path, and handover markers for RViz.
"""
import json
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from quadrotor_msgs.msg import PositionCommand
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker


class FuelRos1Bridge:
    def __init__(self):
        self.tcp_host = os.environ.get('BRIDGE_HOST', '127.0.0.1')
        self.tcp_port = int(os.environ.get('BRIDGE_TCP_PORT', '19701'))
        self.udp_port = int(os.environ.get('BRIDGE_UDP_PORT', '19702'))
        self.init_x = float(os.environ.get('INIT_X', '0.0'))
        self.init_y = float(os.environ.get('INIT_Y', '0.0'))
        self.init_z = float(os.environ.get('INIT_Z', '1.0'))

        self.sock_lock = threading.Lock()
        self.sock = None
        self.last_sensor_pose = None
        self.last_odom_send = 0.0
        self.last_depth_send = 0.0
        self.last_cmd_wall = 0.0
        self.latest_cmd = None
        self.cmd_lock = threading.Lock()
        self.executed_poses = []

        self.cmd_pub = rospy.Publisher('/planning/pos_cmd', PositionCommand, queue_size=10)
        self.traj_pub = rospy.Publisher('/sil_explore/active_traj', Path, queue_size=2)
        self.exec_pub = rospy.Publisher('/sil_explore/executed_path', Path, queue_size=2)
        self.marker_pub = rospy.Publisher('/sil_explore/handover_marker', Marker, queue_size=2)

        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.udp_sock.bind((self.tcp_host, self.udp_port))
        self.udp_sock.settimeout(0.2)

        self.running = True
        self.udp_thread = threading.Thread(target=self._udp_rx_loop, daemon=True)
        self.udp_thread.start()

        rospy.Subscriber('/state_ukf/odom', Odometry, self._on_odom, queue_size=5)
        rospy.Subscriber('/pcl_render_node/sensor_pose', PoseStamped, self._on_pose, queue_size=5)
        rospy.Subscriber('/pcl_render_node/depth', Image, self._on_depth, queue_size=2, buff_size=2**22)

        self.cmd_timer = rospy.Timer(rospy.Duration(0.02), self._publish_pos_cmd)
        rospy.loginfo('[ROS1 Bridge] Ready (TCP -> %s:%d, UDP <- :%d)',
                      self.tcp_host, self.tcp_port, self.udp_port)

    def _ensure_tcp(self):
        if self.sock is not None:
            return self.sock
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(0.5)
            s.connect((self.tcp_host, self.tcp_port))
            s.settimeout(2.0)
            self.sock = s
            rospy.loginfo('[ROS1 Bridge] Connected to ROS2 explorer TCP %s:%d', self.tcp_host, self.tcp_port)
        except OSError:
            self.sock = None
        return self.sock

    def _send_packet(self, kind_byte, payload_bytes):
        with self.sock_lock:
            s = self._ensure_tcp()
            if s is None:
                return
            header = struct.pack('<BI', kind_byte, len(payload_bytes))
            try:
                s.sendall(header + payload_bytes)
            except OSError:
                try:
                    s.close()
                except OSError:
                    pass
                self.sock = None

    def _on_odom(self, msg):
        now = time.monotonic()
        if now - self.last_odom_send < 0.018:
            return
        self.last_odom_send = now
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        stamp = msg.header.stamp.to_sec()
        payload = struct.pack(
            '<11d',
            stamp,
            p.x, p.y, p.z,
            q.x, q.y, q.z, q.w,
            v.x, v.y, v.z,
        )
        self._send_packet(ord('O'), payload)

        # Record executed flight path for RViz (every ~5 cm)
        if not self.executed_poses or (
            (p.x - self.executed_poses[-1].pose.position.x) ** 2
            + (p.y - self.executed_poses[-1].pose.position.y) ** 2
        ) >= 0.05 ** 2:
            ps = PoseStamped()
            ps.header.frame_id = 'world'
            ps.header.stamp = msg.header.stamp
            ps.pose = msg.pose.pose
            self.executed_poses.append(ps)
            if len(self.executed_poses) > 4000:
                self.executed_poses = self.executed_poses[-4000:]

    def _on_pose(self, msg):
        p = msg.pose.position
        q = msg.pose.orientation
        self.last_sensor_pose = (
            msg.header.stamp.to_sec(),
            p.x, p.y, p.z,
            q.x, q.y, q.z, q.w,
        )

    def _on_depth(self, msg):
        if self.last_sensor_pose is None:
            return
        now = time.monotonic()
        if now - self.last_depth_send < 0.08:
            return
        self.last_depth_send = now
        w, h = int(msg.width), int(msg.height)
        if msg.encoding == '32FC1':
            arr_f = np.frombuffer(msg.data, dtype='<f4').reshape(h, w)
            valid = np.isfinite(arr_f) & (arr_f > 0.05) & (arr_f < 60.0)
            # Seal 1-px discrete PCD wall gaps with nearest depth, and map open-space misses
            # to 6.0 m (> max_ray_length=4.8 m) so EGO raycasts free corridors cleanly.
            filled = np.where(valid, arr_f, 99.0).astype(np.float32)
            sealed = cv2.erode(filled, np.ones((3, 3), dtype=np.uint8))
            dense_m = np.where(sealed < 60.0, sealed, 6.0)
            arr_u16 = np.clip(dense_m * 1000.0, 0.0, 65535.0).astype('<u2')
        elif msg.encoding == '16UC1':
            arr_u16 = np.frombuffer(msg.data, dtype='<u2').reshape(h, w)
        else:
            return
        stamp = msg.header.stamp.to_sec()
        _, px, py, pz, qx, qy, qz, qw = self.last_sensor_pose
        meta = struct.pack('<dII7d', stamp, w, h, px, py, pz, qx, qy, qz, qw)
        self._send_packet(ord('D'), meta + arr_u16.tobytes())

    def _udp_rx_loop(self):
        while self.running and not rospy.is_shutdown():
            try:
                data, _ = self.udp_sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                pkt = json.loads(data.decode('utf-8'))
            except (ValueError, UnicodeDecodeError):
                continue
            kind = pkt.get('type')
            if kind == 'cmd':
                with self.cmd_lock:
                    self.latest_cmd = pkt
                    self.last_cmd_wall = time.monotonic()
            elif kind == 'vis':
                self._publish_vis(pkt)

    def _publish_pos_cmd(self, _event):
        with self.cmd_lock:
            pkt = self.latest_cmd
            age = time.monotonic() - self.last_cmd_wall
        cmd = PositionCommand()
        cmd.header.stamp = rospy.Time.now()
        cmd.header.frame_id = 'world'
        cmd.kx = [5.7, 5.7, 6.2]
        cmd.kv = [3.4, 3.4, 4.0]
        cmd.trajectory_flag = PositionCommand.TRAJECTORY_STATUS_READY
        if pkt is not None and age < 0.5:
            p = pkt['p']
            v = pkt['v']
            a = pkt['a']
            cmd.position.x, cmd.position.y, cmd.position.z = float(p[0]), float(p[1]), float(p[2])
            cmd.velocity.x, cmd.velocity.y, cmd.velocity.z = float(v[0]), float(v[1]), float(v[2])
            cmd.acceleration.x, cmd.acceleration.y, cmd.acceleration.z = float(a[0]), float(a[1]), float(a[2])
            cmd.yaw = float(pkt.get('yaw', 0.0))
            cmd.yaw_dot = float(pkt.get('yaw_dot', 0.0))
            cmd.trajectory_id = int(pkt.get('traj_id', 1))
        else:
            # Hold initial hover cleanly before explorer takes over
            cmd.position.x = self.init_x
            cmd.position.y = self.init_y
            cmd.position.z = self.init_z
            cmd.yaw = 0.0
            cmd.yaw_dot = 0.0
            cmd.trajectory_id = 0
        self.cmd_pub.publish(cmd)

    def _publish_vis(self, pkt):
        now = rospy.Time.now()
        pts = pkt.get('traj_pts') or []
        if pts:
            path = Path()
            path.header.frame_id = 'world'
            path.header.stamp = now
            for pt in pts:
                ps = PoseStamped()
                ps.header = path.header
                ps.pose.position.x = float(pt[0])
                ps.pose.position.y = float(pt[1])
                ps.pose.position.z = float(pt[2])
                ps.pose.orientation.w = 1.0
                path.poses.append(ps)
            self.traj_pub.publish(path)

        if self.executed_poses:
            ep = Path()
            ep.header.frame_id = 'world'
            ep.header.stamp = now
            ep.poses = list(self.executed_poses)
            self.exec_pub.publish(ep)

        hp = pkt.get('handover_pt')
        if hp is not None:
            mk = Marker()
            mk.header.frame_id = 'world'
            mk.header.stamp = now
            mk.ns = 'sil_handover'
            mk.id = 0
            mk.type = Marker.SPHERE
            mk.action = Marker.ADD
            mk.pose.position.x = float(hp[0])
            mk.pose.position.y = float(hp[1])
            mk.pose.position.z = float(hp[2])
            mk.pose.orientation.w = 1.0
            mk.scale.x = mk.scale.y = mk.scale.z = 0.22
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 1.0, 0.35, 0.0, 0.95
            self.marker_pub.publish(mk)

    def shutdown(self):
        self.running = False
        try:
            self.udp_sock.close()
        except OSError:
            pass
        with self.sock_lock:
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None


def main():
    rospy.init_node('fuel_ros1_sil_bridge', anonymous=False)
    bridge = FuelRos1Bridge()
    rospy.on_shutdown(bridge.shutdown)
    rospy.spin()


if __name__ == '__main__':
    main()
