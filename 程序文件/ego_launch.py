"""Map-only EGO launch for SIL continuous-handover real-flight stack.

Runs only ego_planner_node for 3D probabilistic depth fusion and 5 cm
/nav/navigation_view export. traj_server is intentionally omitted because
sil_realflight_node.py owns trajectory generation and MAVROS setpoints.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import load_config, intrinsics, valid_height, valid_speed, valid_inflation, inflation_details
from flight_region import goal_region, valid_region
from search_map_runtime import runtime_environment
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def build_planner_parameters():
    c = load_config()
    f = c['flight']
    m = c['map']
    cam = c['camera']
    fx, fy, cx, cy = intrinsics(cam)
    requested = float(os.environ.get('NAV_FLIGHT_HEIGHT', f['height']))
    if not valid_height(c, requested):
        raise ValueError('invalid requested flight height')
    speed = float(os.environ.get('NAV_MAX_VEL', f['max_vel']))
    if not valid_speed(c, speed):
        raise ValueError('invalid requested flight speed')
    inflation = float(os.environ.get('NAV_MAP_INFLATION', m['inflation']))
    if not valid_inflation(c, inflation):
        raise ValueError('invalid requested obstacle inflation')
    m['inflation'] = inflation
    region = (json.loads(os.environ['NAV_FLIGHT_REGION'])
              if 'NAV_FLIGHT_REGION' in os.environ else goal_region(c, f['goal']))
    if not valid_region(c, region):
        raise ValueError('invalid goal region/map resource budget')
    f['fence'] = region['fence']
    m['size'] = region['map_size']
    f['height'] = requested
    f['max_vel'] = speed
    params = {
        'use_sim_time': False,
        'nav/fixed_height': f['height'],
        'fsm/flight_type': 1,
        'nav/web_navigation_view': True,
        'nav/web_view_xy_limit': f['fence'],
        'fsm/initial_replan_interval': 0.15,
        'nav/occupied_goal_nearby_land': False,
        'nav/search_export': True,
        'nav/search_body_radius': float(c['commissioning'].get('body_radius_configured_m', 0.2)),
        'nav/search_revision': os.environ.get('NAV_MAP_REVISION', ''),
        'nav/landing_search_radius': 0.8,
        'nav/landing_site_radius': max(
            float(c['commissioning'].get('body_radius_measured_m') or 0.0),
            float(c['commissioning'].get('body_radius_configured_m') or 0.2),
        ),
        'nav/landing_xy_limit': f['fence'] - 0.3,
        'fsm/thresh_replan_time': 0.6,
        'fsm/thresh_no_replan_meter': 0.15,
        'fsm/planning_horizon': m['planning_horizon'],
        'fsm/planning_horizen_time': 3.0,
        'fsm/emergency_time': 1.2,
        'fsm/realworld_experiment': False,
        'fsm/fail_safe': True,
        'fsm/waypoint_num': 0,
        'grid_map/resolution': m['resolution'],
        'grid_map/map_size_x': m['size'][0],
        'grid_map/map_size_y': m['size'][1],
        'grid_map/map_size_z': m['size'][2],
        'grid_map/local_update_range_x': 6.0,
        'grid_map/local_update_range_y': 6.0,
        'grid_map/local_update_range_z': 3.0,
        'grid_map/obstacles_inflation': inflation_details(c)['effective_m'],
        'grid_map/local_map_margin': round(1.0 / m['resolution']),
        'grid_map/ground_height': -0.01,
        'grid_map/cx': cx,
        'grid_map/cy': cy,
        'grid_map/fx': fx,
        'grid_map/fy': fy,
        'grid_map/use_depth_filter': True,
        'grid_map/depth_filter_tolerance': 0.15,
        'grid_map/depth_filter_maxdist': cam['far'],
        'grid_map/depth_filter_mindist': cam['near'],
        'grid_map/depth_filter_margin': 2,
        'grid_map/k_depth_scaling_factor': 1000.0,
        'grid_map/skip_pixel': m['skip_pixel'],
        'grid_map/p_hit': 0.70,
        'grid_map/p_miss': 0.35,
        'grid_map/p_min': 0.12,
        'grid_map/p_max': 0.90,
        'grid_map/p_occ': 0.70,
        'grid_map/min_ray_length': 0.1,
        'grid_map/max_ray_length': cam['far'],
        'grid_map/virtual_ceil_height': f['z_max'],
        'grid_map/visualization_truncate_height': 2.4,
        'grid_map/show_occ_time': False,
        'grid_map/pose_type': 1,
        'grid_map/frame_id': 'world',
        'grid_map/odom_depth_timeout': f['depth_timeout'],
        'manager/max_vel': f['max_vel'],
        'manager/max_acc': f['max_acc'],
        'manager/max_jerk': 2.0,
        'manager/control_points_distance': 0.15,
        'manager/feasibility_tolerance': 0.05,
        'manager/planning_horizon': m['planning_horizon'],
        'manager/use_distinctive_trajs': True,
        'manager/drone_id': 0,
        'optimization/fixed_end': True,
        'optimization/lambda_smooth': 1.0,
        'optimization/lambda_collision': 1.0,
        'optimization/lambda_feasibility': 0.5,
        'optimization/lambda_fitness': 1.0,
        'optimization/dist0': 0.2,
        'optimization/swarm_clearance': 0.5,
        'optimization/max_vel': f['max_vel'],
        'optimization/max_acc': f['max_acc'],
        'bspline/limit_vel': f['max_vel'],
        'bspline/limit_acc': f['max_acc'],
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
        name='j200_ego_map_only',
        output='screen',
        parameters=[params],
        remappings=remappings,
        additional_env=runtime_environment(Path(__file__).resolve().parents[1]),
    )
    handler = RegisterEventHandler(
        OnProcessExit(
            target_action=planner,
            on_exit=[EmitEvent(event=Shutdown(reason='Required EGO map-only process exited'))],
        )
    )
    return LaunchDescription([handler, planner])
