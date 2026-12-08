param(
    [ValidateSet('start','stop','check','keys','deploy','dryrun','bundlecheck')][string]$Action='check',
    [ValidateRange(0,99)][int]$AircraftId=7,
    [switch]$SelectAircraft
)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8='1'
try {
    $pythonArgs=@()
    $psp=[Environment]::GetEnvironmentVariable('PSP_PATH','Process')
    if (-not $psp) { $psp=[Environment]::GetEnvironmentVariable('PSP_PATH','User') }
    if ($psp -and (Test-Path -LiteralPath (Join-Path $psp 'Python38\python.exe'))) { $python=Join-Path $psp 'Python38\python.exe' }
    elseif (Get-Command py.exe -ErrorAction SilentlyContinue) { $python=(Get-Command py.exe).Source; $pythonArgs=@('-3') }
    elseif (Get-Command python.exe -ErrorAction SilentlyContinue) { $python=(Get-Command python.exe).Source }
    else { throw '找不到 Python 3.8 以上。请配置 PSP_PATH 或安装 Python。' }
    Write-Host ('J200 实飞（SIL连续交接版）· '+$Action+' · 不自动起飞')
    $selectionArgs=@()
    if ($AircraftId -gt 0) { $selectionArgs+=@('--aircraft-id',[string]$AircraftId) }
    if ($SelectAircraft) { $selectionArgs+='--select-aircraft' }
    & $python @pythonArgs -u -X utf8 (Join-Path $PSScriptRoot '程序文件\field_ops.py') $Action @selectionArgs
    if ($LASTEXITCODE -ne 0) { throw "执行失败，退出码 $LASTEXITCODE" }
    exit 0
} catch { Write-Host $_.Exception.Message -ForegroundColor Red; exit 1 }
