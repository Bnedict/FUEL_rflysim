#!/usr/bin/env bash
# Native Jetson Orin NX HITL runner:
#   Real PX4 (HITL with Windows CopterSim + RflySim3D) <-> live MAVROS on NX
#   + Virtual D435i depth sensor (1.软件在环 DepthRenderer driven by real PX4 pose)
#   + Real C++ map-only ego_planner_node
#   + 8.实飞测试_重构_codex优化 (Round-1 FUEL 2D frontend + esdf_obs + no string-pull)
set -eo pipefail

DEV_ROOT="${SIL_DEV_ROOT:-/root/sil_exp2_dev}"
PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HITL_DIR="$PKG_DIR/测试/nx_hitl"
LOG_DIR="${HITL_LOG_DIR:-$DEV_ROOT/hitl_codex8_logs}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
# A live legacy planner would share /nav and setpoint topics even on another web port.
if pgrep -f "[n]x_hitl_explorer_node.py|[s]il_realflight_node.py|[e]go_planner_node" >/dev/null; then
  echo "Existing explorer/map process detected; stop that session before starting Codex 8." >&2
  exit 2
fi
mkdir -p "$LOG_DIR"

source "$DEV_ROOT/env_sil_nx.sh"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-1}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
if [[ -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" && -f /root/script/fastdds_local_domain.xml ]]; then
  export FASTRTPS_DEFAULT_PROFILES_FILE=/root/script/fastdds_local_domain.xml
fi
export PYTHONUNBUFFERED=1

export HITL_HEIGHT="${HITL_HEIGHT:-1.0}"
export HITL_SPEED_TIER="${HITL_SPEED_TIER:-tier1}"
# Profile defaults are selected together inside the controller.
if [[ "$HITL_SPEED_TIER" == "tier1" ]]; then default_v=0.20; default_a=0.25
elif [[ "$HITL_SPEED_TIER" == "tier2" ]]; then default_v=0.35; default_a=0.40
elif [[ "$HITL_SPEED_TIER" == "tier3" ]]; then default_v=0.50; default_a=0.55
else default_v=0.80; default_a=0.90; fi
export HITL_MAX_VEL="${HITL_MAX_VEL:-$default_v}"
export HITL_MAX_ACC="${HITL_MAX_ACC:-$default_a}"
export HITL_INFLATION="${HITL_INFLATION:-0.25}"
export HITL_BOUNDS="${HITL_BOUNDS:--1.3,-1.1,5.9,6.1}"
export HITL_FENCE="${HITL_FENCE:-7.0}"
export HITL_RES="${HITL_RES:-0.05}"
export HITL_DURATION_S="${HITL_DURATION_S:-90}"
export HITL_AUTO_ARM=false
export HITL_PURE_EXPLORE="${HITL_PURE_EXPLORE:-true}"
export HITL_AUTO_LAND="${HITL_AUTO_LAND:-true}"
export HITL_WEB_PORT="${HITL_WEB_PORT:-8175}"
export HITL_SUMMARY_PATH="$LOG_DIR/latest_summary.json"

export PHASE2_USE_SIM_TIME=false
export PHASE2_HEIGHT="$HITL_HEIGHT"
export PHASE2_MAX_VEL="$HITL_MAX_VEL"
export PHASE2_MAX_ACC="$HITL_MAX_ACC"
export PHASE2_INFLATION="$HITL_INFLATION"
export PHASE2_FENCE="$HITL_FENCE"
export PHASE2_RES="$HITL_RES"
export PHASE2_Z_MAX=2.5
export PHASE2_MAP_SIZE_X=16.0
export PHASE2_MAP_SIZE_Y=16.0
export PHASE2_MAP_SIZE_Z=3.5
export PHASE2_BODY_RADIUS=0.20
export PHASE2_REVISION=nx_hitl_codex8
export PHASE2_CAM_WIDTH=320
export PHASE2_CAM_HEIGHT=240
export PHASE2_HFOV_DEG=87.0
export PHASE2_VFOV_DEG=58.0
export PHASE2_CAM_NEAR=0.25
export PHASE2_CAM_FAR=5.0
export PHASE2_DEPTH_MAXDIST=5.0
export PHASE2_USE_DEPTH_FILTER=true
export PHASE2_SKIP_PIXEL=4
export PHASE2_DEPTH_TIMEOUT=1.5

EGO_PID=""
SENSOR_PID=""

cleanup() {
  set +e
  # Only terminate process groups created by this runner; preserve MAVROS and other versions.
  for group in "$SENSOR_PID" "$EGO_PID"; do
    if [[ -n "$group" ]]; then kill -TERM -- "-$group" >/dev/null 2>&1 || true; fi
  done
  sleep 0.5
  for group in "$SENSOR_PID" "$EGO_PID"; do
    if [[ -n "$group" ]]; then kill -KILL -- "-$group" >/dev/null 2>&1 || true; fi
  done
}
trap cleanup EXIT INT TERM

echo "[NX-HITL] ROS_DOMAIN_ID=$ROS_DOMAIN_ID  Bounds=$HITL_BOUNDS  v=$HITL_MAX_VEL  a=$HITL_MAX_ACC  h=$HITL_HEIGHT  auto_arm=$HITL_AUTO_ARM"
echo "[NX-HITL] Web UI: http://$(hostname -I | awk '{print $1}'):${HITL_WEB_PORT}/"
echo "[NX-HITL] Logs: $LOG_DIR/latest_hitl.log  $HITL_SUMMARY_PATH"

# 0. Pre-build Stage-1 C++ planner kernel cache (non-fatal: falls back to Python spawn pool)
python3 "$PKG_DIR/程序文件/sil_cpp_runtime.py" --build || true

# 1. Start map-only C++ ego_planner_node (never touches running mavros_node)
setsid ros2 launch "$PKG_DIR/测试/phase2_ego_sil_launch.py" >"$LOG_DIR/ego_map_only.log" 2>&1 &
EGO_PID=$!
sleep 2

# 2. Start virtual D435i depth sensor driven by real PX4 /mavros/local_position/odom
setsid python3 "$HITL_DIR/nx_hitl_virtual_sensor.py" >"$LOG_DIR/virtual_sensor.log" 2>&1 &
SENSOR_PID=$!
sleep 1
kill -0 "$EGO_PID" "$SENSOR_PID"

# 3. Start SIL C2 continuous-handover explorer talking to real PX4 MAVROS
python3 "$HITL_DIR/nx_hitl_explorer_node.py" 2>&1 \
  | tee "$LOG_DIR/hitl_${RUN_TS}.log" "$LOG_DIR/latest_hitl.log"
