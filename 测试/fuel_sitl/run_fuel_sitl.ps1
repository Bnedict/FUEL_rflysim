param(
    [ValidateSet('office.pcd','pillar.pcd','office2.pcd','office3.pcd')][string]$Scene = 'office.pcd',
    [double]$MaxVel = 0.50,
    [double]$MaxAcc = 0.55,
    [double]$DurationS = 45,
    [string]$Bounds = '',
    [switch]$FullMap,
    [switch]$Rviz
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

if ($FullMap) {
    if (-not $PSBoundParameters.ContainsKey('MaxVel')) { $MaxVel = 0.90 }
    if (-not $PSBoundParameters.ContainsKey('MaxAcc')) { $MaxAcc = 1.00 }
    if (-not $PSBoundParameters.ContainsKey('DurationS')) { $DurationS = 180 }
} elseif (-not $Bounds) {
    $Bounds = '-4.0,-4.0,4.0,4.0'
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$drive = $scriptDir.Substring(0, 1).ToLowerInvariant()
$rest = $scriptDir.Substring(2).Replace('\', '/')
$linuxScript = "/mnt/$drive$rest/run_fuel_sitl.sh"
$rvizFlag = if ($Rviz) { 'true' } else { 'false' }
$fullMapFlag = if ($FullMap) { 'true' } else { 'false' }

Write-Host "[FUEL-SITL] Launching in WSL RflySim-20.04: scene=$Scene full_map=$fullMapFlag v=$MaxVel a=$MaxAcc duration=${DurationS}s rviz=$rvizFlag"

$boundsEnv = if ($Bounds) { "FUEL_BOUNDS='$Bounds' " } else { '' }
$cmd = "sed -i 's/\r$//' `"$linuxScript`" 2>/dev/null || true; FUEL_SCENE=$Scene FUEL_FULL_MAP=$fullMapFlag FUEL_MAX_VEL=$MaxVel FUEL_MAX_ACC=$MaxAcc FUEL_DURATION_S=$DurationS ${boundsEnv}FUEL_RVIZ=$rvizFlag bash `"$linuxScript`""
$b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($cmd))

& wsl.exe -d RflySim-20.04 -- bash -lc "echo $b64 | base64 -d | bash -s"
$code = $LASTEXITCODE
if ($code -ne 0) { exit $code }
