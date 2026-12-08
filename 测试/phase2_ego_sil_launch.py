"""Map-only EGO launch for Docker Phase 2 closed-loop verification.

Starts ONLY ego_planner_node (zero traj_server, zero PX4/CopterSim) using
PHASE2_* environment overrides with .207 defaults so tests remain decoupled from
writable filesystem state inside the read-only container mount.
"""
import os
import math
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def _env_float(name, default):
    val = os.environ.get(name)
    return float(default) if val is None or val == '' else float(val)


def _env_int(name, default):
    val = os.environ.get(name)
    return int(default) if val is None or val == '' else int(val)


def _env_bool(name, default):
    val = os.environ.get(name)
    if val is None or val == '':
        return bool(default)
    return str(val).strip().lower() in ('1', 'true', 'yes', 'on')


def _default_intrinsics():
    w = _env_int('PHASE2_CAM_WIDTH', 320)
    h = _env_int('PHASE2_CAM_HEIGHT', 240)
    hfov = math.radians(_env_float('PHASE2_HFOV_DEG', 87.0))
    vfov = math.radians(_env_float('PHASE2_VFOV_DEG', 58.0))
    fx = _env_float('PHASE2_FX', w / (2.0 * math.tan(0.5 * hfov)))
    fy = _env_float('PHASE2_FY', h / (2.0 * math.tan(0.5 * vfov)))
    cx = _env_float('PHASE2_CX', 0.5 * w)
    cy = _env_float('PHASE2_CY', 0.5 * h)
    return fx, fy, cx, cy


def build_planner_parameters():
    height = _env_float('PHASE2_HEIGHT', 0.4)
    max_vel = _env_float('PHASE2_MAX_VEL', 0.2)
    max_acc = _env_float('PHASE2_MAX_ACC', 0.25)
    max_jerk = _env_float('PHASE2_MAX_JERK', 2.0)
    inflation = _env_float('PHASE2_INFLATION', 0.15)
    fence = _env_float('PHASE2_FENCE', 2.5)
    z_max = _env_float('PHASE2_Z_MAX', 2.2)
    res = _env_float('PHASE2_RES', 0.05)
    map_x = _env_float('PHASE2_MAP_SIZE_X', 8.0)
    map_y = _env_float('PHASE2_MAP_SIZE_Y', 8.0)
    map_z = _env_float('PHASE2_MAP_SIZE_Z', 3.0)
    horizon = _env_float('PHASE2_PLANNING_HORIZON', 3.0)
    body_radius = _env_float('PHASE2_BODY_RADIUS', 0.20)
    revision = os.environ.get('PHASE2_REVISION', 'phase2_rev0')
    use_sim_time = _env_bool('PHASE2_USE_SIM_TIME', True)
    cam_near = _env_float('PHASE2_CAM_NEAR', 0.25)
    cam_far = _env_float('PHASE2_CAM_FAR', 5.0)
    depth_maxdist = _env_float('PHASE2_DEPTH_MAXDIST', cam_far)
    use_depth_filter = _env_bool('PHASE2_USE_DEPTH_FILTER', True)
    skip_pixel = _env_int('PHASE2_SKIP_PIXEL', 2)
    depth_timeout = _env_float('PHASE2_DEPTH_TIMEOUT', 1.2)
    fx, fy, cx, cy = _default_intrinsics()

    params = {
        'use_sim_time': use_sim_time,
        'nav/fixed_height': height,
        'fsm/flight_type': 1,
        'nav/web_navigation_view': True,
        'nav/web_view_xy_limit': fence,
        'fsm/initial_replan_interval': 0.15,
        'nav/occupied_goal_nearby_land': False,
        'nav/search_export': True,
        'nav/search_body_radius': body_radius,
        'nav/search_revision': revision,
        'nav/landing_search_radius': 0.8,
        'nav/landing_site_radius': body_radius,
        'nav/landing_xy_limit': fence - 0.3,
        'fsm/thresh_replan_time': 0.6,
        'fsm/thresh_no_replan_meter': 0.15,
        'fsm/planning_horizon': horizon,
        'fsm/planning_horizen_time': 3.0,
        'fsm/emergency_time': 1.2,
        'fsm/realworld_experiment': False,
        'fsm/fail_safe': True,
        'fsm/waypoint_num': 0,
        'grid_map/resolution': res,
        'grid_map/map_size_x': map_x,
        'grid_map/map_size_y': map_y,
        'grid_map/map_size_z': map_z,
        'grid_map/local_update_range_x': 6.0,
        'grid_map/local_update_range_y': 6.0,
        'grid_map/local_update_range_z': 3.0,
        'grid_map/obstacles_inflation': inflation,
        'grid_map/local_map_margin': round(1.0 / res),
        'grid_map/ground_height': -0.01,
        'grid_map/cx': cx,
        'grid_map/cy': cy,
        'grid_map/fx': fx,
        'grid_map/fy': fy,
        'grid_map/use_depth_filter': use_depth_filter,
        'grid_map/depth_filter_tolerance': 0.15,
        'grid_map/depth_filter_maxdist': depth_maxdist,
        'grid_map/depth_filter_mindist': cam_near,
        'grid_map/depth_filter_margin': 2,
        'grid_map/k_depth_scaling_factor': 1000.0,
        'grid_map/skip_pixel': skip_pixel,
        'grid_map/p_hit': 0.70,
        'grid_map/p_miss': 0.35,
        'grid_map/p_min': 0.12,
        'grid_map/p_max': 0.90,
        'grid_map/p_occ': 0.70,
        'grid_map/min_ray_length': 0.1,
        'grid_map/max_ray_length': cam_far,
        'grid_map/virtual_ceil_height': z_max,
        'grid_map/visualization_truncate_height': 2.4,
        'grid_map/show_occ_time': False,
        'grid_map/pose_type': 1,
        'grid_map/frame_id': 'world',
        'grid_map/odom_depth_timeout': depth_timeout,
        'manager/max_vel': max_vel,
        'manager/max_acc': max_acc,
        'manager/max_jerk': max_jerk,
        'manager/control_points_distance': 0.15,
        'manager/feasibility_tolerance': 0.05,
        'manager/planning_horizon': horizon,
        'manager/use_distinctive_trajs': True,
        'manager/drone_id': 0,
        'optimization/fixed_end': True,
        'optimization/lambda_smooth': 1.0,
        'optimization/lambda_collision': 1.0,
        'optimization/lambda_feasibility': 0.5,
        'optimization/lambda_fitness': 1.0,
        'optimization/dist0': 0.2,
        'optimization/swarm_clearance': 0.5,
        'optimization/max_vel': max_vel,
        'optimization/max_acc': max_acc,
        'bspline/limit_vel': max_vel,
        'bspline/limit_acc': max_acc,
        'bspline/limit_ratio': 1.05,
        'prediction/obj_num': 0,
        'prediction/lambda': 1.0,
        'prediction/predict_rate': 1.0,
    }
    remappings = [
        ('odom_world', '/nav/odom'),
        ('grid_map/odom', '/nav/odom'),
        ('grid_map/depth', '/nav/depth'),
        ('grid_map/pose', '/nav/camera_pose'),
        ('grid_map/cloud', '/nav/unused_cloud'),
        ('grid_map/navigation_view', '/nav/navigation_view'),
        ('grid_map/occupancy_inflate', '/nav/map'),
        ('grid_map/fused', '/nav/map_ready'),
        ('planning/bspline', '/nav/unused_ego_bspline'),
        ('planning/broadcast_bspline_to_planner', '/nav/swarm_unused_in'),
        ('planning/broadcast_bspline_from_planner', '/nav/swarm_unused_out'),
    ]
    return params, remappings


def generate_launch_description():
    params, remappings = build_planner_parameters()
    planner = Node(
        package='ego_planner',
        executable='ego_planner_node',
        name='phase2_ego_map_only',
        output='screen',
        parameters=[params],
        remappings=remappings,
    )
    handler = RegisterEventHandler(
        OnProcessExit(
            target_action=planner,
            on_exit=[EmitEvent(event=Shutdown(reason='Phase 2 EGO map-only process exited'))],
        )
    )
    return LaunchDescription([handler, planner])
