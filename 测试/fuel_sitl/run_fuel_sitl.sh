#!/usr/bin/env bash
# End-to-end WSL SITL: FUEL ROS 1 SO3 virtual flight controller + 3D PCD scene
# + Docker ROS 2 Humble LIVE C++ ego_planner_node + SIL Iter 01-05 C2 handover explorer.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PKG_DIR="$(cd "$TEST_DIR/.." && pwd)"
EXP2_DIR="$(cd "$PKG_DIR/.." && pwd)"
SEARCH_ROOT="$(cd "$EXP2_DIR/.." && pwd)"
EXP2_NAME="$(basename "$EXP2_DIR")"
PKG_NAME="$(basename "$PKG_DIR")"

SCENE="${FUEL_SCENE:-office.pcd}"
FULL_MAP="${FUEL_FULL_MAP:-false}"
RVIZ="${FUEL_RVIZ:-false}"
if [[ "$FULL_MAP" == "true" ]]; then
  DURATION_S="${FUEL_DURATION_S:-180}"
  MAX_VEL="${FUEL_MAX_VEL:-0.90}"
  MAX_ACC="${FUEL_MAX_ACC:-1.00}"
  if [[ -z "${FUEL_BOUNDS:-}" ]]; then
    case "$SCENE" in
      office.pcd)  BOUNDS="-7.5,-14.8,7.3,14.8" ;;
      office2.pcd) BOUNDS="-9.6,-9.6,9.7,9.7" ;;
      office3.pcd) BOUNDS="-9.4,-14.0,9.6,14.2" ;;
      pillar.pcd)  BOUNDS="-7.0,-13.4,7.0,13.4" ;;
      *)           BOUNDS="-7.5,-14.8,7.3,14.8" ;;
    esac
  else
    BOUNDS="$FUEL_BOUNDS"
  fi
else
  DURATION_S="${FUEL_DURATION_S:-45}"
  MAX_VEL="${FUEL_MAX_VEL:-0.50}"
  MAX_ACC="${FUEL_MAX_ACC:-0.55}"
  BOUNDS="${FUEL_BOUNDS:--4.0,-4.0,4.0,4.0}"
fi
HEIGHT="${FUEL_HEIGHT:-1.0}"
INFLATION="${FUEL_INFLATION:-0.25}"

read -r AUTO_FENCE AUTO_MAP_X AUTO_MAP_Y AUTO_RES AUTO_VP_SP AUTO_MIN_GAIN < <(python3 - "$BOUNDS" "$FULL_MAP" <<'PY'
import math, sys
b = [float(x) for x in sys.argv[1].split(',')]
full = sys.argv[2].lower() == 'true'
max_ax = max(abs(b[0]), abs(b[2]))
max_ay = max(abs(b[1]), abs(b[3]))
span = max(b[2] - b[0], b[3] - b[1])
fence = round(max(5.5, max(max_ax, max_ay) + 1.5), 2)
map_x = float(max(16, int(math.ceil(2.0 * max_ax + 4.0))))
map_y = float(max(16, int(math.ceil(2.0 * max_ay + 4.0))))
res = 0.10 if (full or span > 12.0) else 0.05
vp_sp = 0.75 if res >= 0.09 else 0.55
min_gain = 2.5 if res >= 0.09 else 4.5
print(fence, map_x, map_y, res, vp_sp, min_gain)
PY
)

FENCE="${FUEL_FENCE:-$AUTO_FENCE}"
MAP_SIZE_X="${FUEL_MAP_SIZE_X:-$AUTO_MAP_X}"
MAP_SIZE_Y="${FUEL_MAP_SIZE_Y:-$AUTO_MAP_Y}"
RES="${FUEL_RES:-$AUTO_RES}"
GLOBAL_TOUR="${FUEL_GLOBAL_TOUR:-true}"
VIEWPOINT_SPACING="${FUEL_VIEWPOINT_SPACING:-$AUTO_VP_SP}"
MIN_VIEW_GAIN="${FUEL_MIN_VIEW_GAIN:-$AUTO_MIN_GAIN}"
LOG_DIR="${FUEL_LOG_DIR:-/tmp/fuel_sitl_logs}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
INIT_X="${INIT_X:-0.0}"
INIT_Y="${INIT_Y:-0.0}"
INIT_Z="${INIT_Z:-$HEIGHT}"
CONTAINER_NAME="fuel-sil-explore-$$"

ROS1_LAUNCH_PID=""
ROS1_BRIDGE_PID=""

cleanup() {
  set +e
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  if [[ -n "$ROS1_BRIDGE_PID" ]]; then kill -TERM "$ROS1_BRIDGE_PID" >/dev/null 2>&1 || true; fi
  if [[ -n "$ROS1_LAUNCH_PID" ]]; then kill -TERM -"$ROS1_LAUNCH_PID" >/dev/null 2>&1 || kill -TERM "$ROS1_LAUNCH_PID" >/dev/null 2>&1 || true; fi
  sleep 1
  if [[ -n "$ROS1_LAUNCH_PID" ]]; then kill -KILL -"$ROS1_LAUNCH_PID" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT INT TERM

echo "[FUEL-SITL] Scene=$SCENE  FullMap=$FULL_MAP  Bounds=$BOUNDS  Map=${MAP_SIZE_X}x${MAP_SIZE_Y}  Res=$RES  Fence=$FENCE  v=$MAX_VEL  a=$MAX_ACC  h=$HEIGHT  inf=$INFLATION  duration=${DURATION_S}s  rviz=$RVIZ"

# 1. Start FUEL ROS 1 SO3 simulator + pcl_render_node + map_pub
(
  source /root/fuel_ws/env_fuel.sh
  exec roslaunch "$SCRIPT_DIR/fuel_so3_sim.launch" \
    scene_pcd:="/root/fuel_ws/src/FUEL/uav_simulator/map_generator/resource/$SCENE" \
    init_x:="$INIT_X" init_y:="$INIT_Y" init_z:="$INIT_Z" \
    rviz:="$RVIZ" rviz_config:="$SCRIPT_DIR/fuel_sil_explore.rviz" \
    >/tmp/fuel_so3_ros1.log 2>&1
) &
ROS1_LAUNCH_PID=$!

# Wait for ROS 1 master + /state_ukf/odom
echo "[FUEL-SITL] Waiting for FUEL SO3 simulator (/state_ukf/odom)..."
(
  source /root/fuel_ws/env_fuel.sh
  for _ in $(seq 1 40); do
    if rostopic list 2>/dev/null | grep -q '^/state_ukf/odom$'; then
      exit 0
    fi
    sleep 0.5
  done
  echo "ERROR: /state_ukf/odom did not appear; tail /tmp/fuel_so3_ros1.log:" >&2
  tail -n 30 /tmp/fuel_so3_ros1.log >&2 || true
  exit 1
)

# 2. Start ROS 1 loopback bridge
(
  source /root/fuel_ws/env_fuel.sh
  export INIT_X="$INIT_X" INIT_Y="$INIT_Y" INIT_Z="$INIT_Z"
  exec python3 "$SCRIPT_DIR/ros1_fuel_bridge.py" >/tmp/fuel_ros1_bridge.log 2>&1
) &
ROS1_BRIDGE_PID=$!
sleep 1

# 3. Start Docker ROS 2 Humble container: map-only C++ ego_planner_node + SIL C2 handover explore
INNER_SCRIPT=$(cat <<EOF
set -eo pipefail
export LANG=C.UTF-8
export LC_ALL=C.UTF-8
source /opt/ros/humble/setup.bash
source /opt/nav_ws/install/setup.bash

PKG_DIR="/workspace_ro/$EXP2_NAME/$PKG_NAME"
EXP1_PROG=\$(dirname "\$(find /workspace_ro -maxdepth 4 -type f -name 'frames.py' | head -n1)")
EXP2_RF_PROG=\$(dirname "\$(find "/workspace_ro/$EXP2_NAME" -maxdepth 3 -type f -name 'field_grid.py' | head -n1)")
PKG_PROG=\$(dirname "\$(find "\$PKG_DIR" -maxdepth 2 -type f -name 'sil_realflight_node.py' | head -n1)")
export PYTHONPATH="\$PKG_PROG:\$EXP2_RF_PROG:\$EXP1_PROG:\${PYTHONPATH:-}"

export PHASE2_USE_SIM_TIME=false
export PHASE2_HEIGHT="$HEIGHT"
export PHASE2_MAX_VEL="$MAX_VEL"
export PHASE2_MAX_ACC="$MAX_ACC"
export PHASE2_INFLATION="$INFLATION"
export PHASE2_FENCE="$FENCE"
export PHASE2_Z_MAX=2.5
export PHASE2_RES="$RES"
export PHASE2_MAP_SIZE_X="$MAP_SIZE_X"
export PHASE2_MAP_SIZE_Y="$MAP_SIZE_Y"
export PHASE2_MAP_SIZE_Z=4.0
export PHASE2_BODY_RADIUS=0.20
export PHASE2_REVISION=fuel_sitl_v1
export PHASE2_CAM_WIDTH=640
export PHASE2_CAM_HEIGHT=480
export PHASE2_FX=387.229
export PHASE2_FY=387.229
export PHASE2_CX=321.046
export PHASE2_CY=243.449
export PHASE2_CAM_NEAR=0.25
export PHASE2_CAM_FAR=4.8
export PHASE2_DEPTH_MAXDIST=20.0
export PHASE2_USE_DEPTH_FILTER=true
export PHASE2_SKIP_PIXEL=4
export PHASE2_DEPTH_TIMEOUT=1.5

ros2 launch "\$PKG_DIR/测试/phase2_ego_sil_launch.py" >/tmp/ego_map_only.log 2>&1 &
EGO_PID=\$!
trap 'kill -TERM \$EGO_PID >/dev/null 2>&1 || true; pkill -TERM ego_planner_node >/dev/null 2>&1 || true; sleep 0.5; kill -KILL \$EGO_PID >/dev/null 2>&1 || true' EXIT
sleep 2

export FUEL_HEIGHT="$HEIGHT"
export FUEL_MAX_VEL="$MAX_VEL"
export FUEL_MAX_ACC="$MAX_ACC"
export FUEL_INFLATION="$INFLATION"
export FUEL_BOUNDS="$BOUNDS"
export FUEL_FENCE="$FENCE"
export FUEL_RES="$RES"
export FUEL_DURATION_S="$DURATION_S"
export FUEL_GLOBAL_TOUR="$GLOBAL_TOUR"
export FUEL_VIEWPOINT_SPACING="$VIEWPOINT_SPACING"
export FUEL_MIN_VIEW_GAIN="$MIN_VIEW_GAIN"
export FUEL_SUMMARY_PATH="/fuel_logs/latest_summary.json"
export FUEL_SUMMARY_ARCHIVE="/fuel_logs/summary_${RUN_TS}.json"
python3 "\$PKG_DIR/测试/fuel_sitl/ros2_sil_explorer_node.py"
EOF
)

B64_CMD=$(printf '%s' "$INNER_SCRIPT" | base64 -w0)

echo "[FUEL-SITL] Starting ROS 2 Humble C++ EGO + SIL C2 explorer container..."
echo "[FUEL-SITL] Host logs: $LOG_DIR/latest_explorer.log  $LOG_DIR/latest_summary.json"
docker run --rm --name "$CONTAINER_NAME" --network host --ipc host \
  -v "${SEARCH_ROOT}:/workspace_ro:ro" \
  -v "${LOG_DIR}:/fuel_logs:rw" \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e ROS_LOCALHOST_ONLY=0 \
  -e ROS_DOMAIN_ID=197 \
  -e PYTHONUNBUFFERED=1 \
  j200-ego-sil:humble-v1 \
  bash -lc "echo $B64_CMD | base64 -d | bash -s" 2>&1 \
  | tee "$LOG_DIR/explorer_${RUN_TS}.log" "$LOG_DIR/latest_explorer.log"
