$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$testDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pkgDir = Split-Path -Parent $testDir
$exp2Dir = Split-Path -Parent $pkgDir
$searchRoot = Split-Path -Parent $exp2Dir

$exp2Name = Split-Path -Leaf $exp2Dir
$pkgName = Split-Path -Leaf $pkgDir
$testName = Split-Path -Leaf $testDir

$drive = $searchRoot.Substring(0, 1).ToLowerInvariant()
$rest = $searchRoot.Substring(2).Replace('\', '/')
$rootLinux = "/mnt/$drive$rest"

Write-Host "[Phase2 Docker] Mounted search root: $searchRoot -> $rootLinux"

$scriptBody = @"
set -eo pipefail
export LANG=C.UTF-8
export LC_ALL=C.UTF-8
source /opt/ros/humble/setup.bash
source /opt/nav_ws/install/setup.bash

PKG_DIR="/workspace_ro/$exp2Name/$pkgName"
TEST_DIR="`$PKG_DIR/$testName"
test -d "`$TEST_DIR" || { echo "ERROR: TEST_DIR not mounted: `$TEST_DIR" >&2; exit 2; }

EXP1_PROG=`$(dirname "`$(find /workspace_ro -maxdepth 4 -type f -name 'frames.py' | head -n1)")
EXP2_RF_PROG=`$(dirname "`$(find "/workspace_ro/$exp2Name" -maxdepth 3 -type f -name 'field_grid.py' | head -n1)")
PKG_PROG=`$(dirname "`$(find "`$PKG_DIR" -maxdepth 2 -type f -name 'sil_realflight_node.py' | head -n1)")
export PYTHONPATH="`$PKG_PROG:`$EXP2_RF_PROG:`$EXP1_PROG:`${PYTHONPATH:-}"

echo "=== [1/3] test_sil_grid_adapter.py ==="
python3 "`$TEST_DIR/test_sil_grid_adapter.py" -v
echo "=== [2/3] test_replay_207_maps.py ==="
python3 "`$TEST_DIR/test_replay_207_maps.py" -v
echo "=== [3/3] test_phase2_ego_closed_loop.py ==="
python3 "`$TEST_DIR/test_phase2_ego_closed_loop.py" -v
"@ -replace "`r`n", "`n"

$scriptB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($scriptBody))
$asciiCmd = "echo $scriptB64 | base64 -d | bash -s"

& wsl.exe -d RflySim-20.04 -- docker run --rm --ipc host `
    -v "${rootLinux}:/workspace_ro:ro" `
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp `
    -e ROS_LOCALHOST_ONLY=0 `
    -e ROS_DOMAIN_ID=196 `
    -e PYTHONUNBUFFERED=1 `
    j200-ego-sil:humble-v1 `
    bash -lc "$asciiCmd"

$code = $LASTEXITCODE
if ($code -ne 0) {
    exit $code
}
Write-Host "[Phase2 Docker] All verification suites passed."
