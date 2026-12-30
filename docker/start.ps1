#requires -Version 5.1
# Thunder Docker runtime controller. Invoked by start.bat.
# Keep this file ASCII-only for Windows PowerShell 5.1 compatibility.

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot
$script:EnvFile = Join-Path $RepoRoot ".env.docker"
$script:EnvExample = Join-Path $RepoRoot "docker\.env.example"

function Show-Usage {
    Write-Host @"
Thunder Docker start/stop controller

Usage:
  start.bat [action] [target] [--yes]

Actions:
  up | start | all       Start backend + frontend (default when no action is given)
  backend                Start backend only
  frontend               Start frontend (auto-starts backend dependency). If dashboard/ changed
                         (Vue/static), rebuild first: start.bat rebuild frontend
  stop [target]          Stop backend/frontend containers (default target: all)
  down                   Remove containers/network, keep data volumes
  restart [target]       Restart backend/frontend/all and wait for health
  status                 Show container status and endpoint health
  logs [target]          Follow logs for backend/frontend/all
  rebuild [target]       Rebuild images without cache, then start
  reset [--yes]          Remove containers AND data volumes (asks for confirmation)
  help                   Show this help

Targets:
  all (default), backend, frontend

Examples:
  start.bat
  start.bat up
  start.bat backend
  start.bat frontend
  start.bat stop
  start.bat stop frontend
  start.bat restart backend
  start.bat logs backend
  start.bat status
  start.bat down
  start.bat reset --yes

Notes:
  * Run setup.bat once before the first start.bat up (imports data into named volumes).
  * No MySQL is used; DuckDB and Parquet/.npy files live in Docker volumes.
  * Data volumes: thunder_data, thunder_artifacts, thunder_figures,
    thunder_results_store, thunder_figures_store.
"@
}

function Fail([string]$Message) {
    Write-Host "[start] ERROR: $Message" -ForegroundColor Red
    exit 1
}

$Action = ""
$Target = ""
$Yes = $false
$Help = $false

$argv = @($args)
for ($i = 0; $i -lt $argv.Count; $i++) {
    $a = [string]$argv[$i]
    if ($a -eq "--help" -or $a -eq "-h") {
        $Help = $true
    }
    elseif ($a -eq "--yes" -or $a -eq "-y") {
        $Yes = $true
    }
    elseif ($a.StartsWith("-")) {
        Fail "Unknown option: $a (use --help)"
    }
    elseif ($Action -eq "") {
        $Action = $a.ToLowerInvariant()
    }
    elseif ($Target -eq "") {
        $Target = $a.ToLowerInvariant()
    }
    else {
        Fail "Too many arguments: $a (use --help)"
    }
}

if ($Help -or $Action -eq "help") {
    Show-Usage
    exit 0
}
if ($Action -eq "") { $Action = "up" }

function Test-DockerReady {
    try {
        & cmd /c "docker info >nul 2>nul"
        if ($LASTEXITCODE -ne 0) { return $false }
        & cmd /c "docker compose version >nul 2>nul"
        if ($LASTEXITCODE -ne 0) { return $false }
        return $true
    }
    catch {
        return $false
    }
}

if (-not (Test-DockerReady)) {
    Fail "Docker CLI / Docker Compose v2 / Docker daemon is not available. Start Docker Desktop and retry."
}

if (-not (Test-Path -LiteralPath $script:EnvFile)) {
    Copy-Item -LiteralPath $script:EnvExample -Destination $script:EnvFile
    Write-Host "[start] created .env.docker from docker/.env.example"
}

function Get-EnvValue([string]$Key, [string]$Default) {
    foreach ($line in (Get-Content -LiteralPath $script:EnvFile -Encoding UTF8)) {
        if ($line -match ("^\s*" + [regex]::Escape($Key) + "=(.*)$")) {
            $v = $Matches[1].Trim()
            if ($v -ne "") { return $v }
        }
    }
    return $Default
}

$BackendPort = Get-EnvValue "BACKEND_PORT" "8000"
$FrontendPort = Get-EnvValue "FRONTEND_PORT" "8080"
$ReleaseValue = Get-EnvValue "RELEASE_VERSION" "202606-v1"
$BackendUrl = "http://127.0.0.1:$BackendPort"
$FrontendUrl = "http://127.0.0.1:$FrontendPort"
$ComposeBase = @("compose", "--env-file", ".env.docker")
$script:HealthFailed = $false

function Invoke-Compose {
    param([string[]]$ComposeArgs)
    & docker @ComposeBase @ComposeArgs
    if ($LASTEXITCODE -ne 0) {
        Fail "docker compose $($ComposeArgs -join ' ') failed (exit $LASTEXITCODE)"
    }
}

function Get-ServiceList([string]$T) {
    $t2 = $T
    if ($t2 -eq "") { $t2 = "all" }
    switch ($t2) {
        "all" { return @("backend", "frontend") }
        "backend" { return @("backend") }
        "frontend" { return @("frontend") }
        default { Fail "Invalid target '$T'. Use all | backend | frontend." }
    }
}

function Test-Url([string]$Url) {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3 -ErrorAction Stop
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 400)
    }
    catch {
        return $false
    }
}

function Wait-Http([string]$Url, [string]$Name, [int]$TimeoutSec = 120) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-Url $Url) {
            Write-Host "[start] $Name is ready: $Url"
            return $true
        }
        Start-Sleep -Seconds 2
    }
    Write-Host "[start] ERROR: timed out waiting for $Name at $Url" -ForegroundColor Red
    Write-Host "[start]        Check logs with: start.bat logs" -ForegroundColor Yellow
    Write-Host "[start]        If the host port is already used by another process, choose other ports, e.g.:" -ForegroundColor Yellow
    Write-Host "[start]          setup.bat --backend-port 18000 --frontend-port 18080   (then start.bat up)" -ForegroundColor Yellow
    return $false
}

function Show-Endpoints {
    Write-Host ""
    Write-Host "  Frontend : $FrontendUrl/"
    Write-Host "  Backend  : $BackendUrl/api/health"
    Write-Host "  Swagger  : $BackendUrl/docs"
    Write-Host "  Release  : $ReleaseValue"
    Write-Host "  Stop     : start.bat stop"
    Write-Host "  Logs     : start.bat logs"
    Write-Host ""
}

function Test-ImageExists([string]$ImageName) {
    & cmd /c "docker image inspect $ImageName >nul 2>nul"
    return ($LASTEXITCODE -eq 0)
}

function Ensure-Images([string[]]$SvcList) {
    foreach ($svc in $SvcList) {
        if ($svc -eq "backend") { $img = "thunder-backend:local" }
        elseif ($svc -eq "frontend") { $img = "thunder-frontend:local" }
        else { continue }
        if (-not (Test-ImageExists $img)) {
            Write-Host "[start] image $img not found; building $svc (first build can take several minutes) ..."
            Invoke-Compose @("build", $svc)
        }
    }
}

function Start-Services([string]$T) {
    $svcs = Get-ServiceList $T
    $needed = @($svcs)
    if (($needed -contains "frontend") -and (-not ($needed -contains "backend"))) { $needed += "backend" }
    Ensure-Images $needed
    Write-Host "[start] docker compose up -d $($svcs -join ' ')"
    Invoke-Compose (@("up", "-d") + $svcs)
    if ($svcs -contains "backend") {
        if (-not (Wait-Http "$BackendUrl/api/health" "backend" 120)) { $script:HealthFailed = $true }
    } elseif ($T -eq "all") {
        if (-not (Wait-Http "$BackendUrl/api/health" "backend" 120)) { $script:HealthFailed = $true }
    }
    if ($svcs -contains "frontend") {
        if (-not (Wait-Http "$FrontendUrl/healthz" "frontend" 120)) { $script:HealthFailed = $true }
    }
    if (($svcs -contains "frontend") -and (-not ($svcs -contains "backend"))) {
        if (-not (Wait-Http "$BackendUrl/api/health" "backend (frontend dependency)" 120)) { $script:HealthFailed = $true }
    }
    Write-Host "[start] container status:"
    Invoke-Compose @("ps", "backend", "frontend")
}

function Test-DataVolume {
    & cmd /c "docker volume inspect thunder_data >nul 2>nul"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[start] NOTE: Docker volume 'thunder_data' not found. If you have not imported data yet, run: setup.bat" -ForegroundColor Yellow
        Write-Host "[start]       The legacy mock backend/frontend can still start, but real artifacts/data need setup.bat."
    }
}

switch ($Action) {
    "up" {
        $t = $Target
        if ($t -eq "") { $t = "all" }
        Test-DataVolume
        Start-Services $t
        Show-Endpoints
    }
    "start" {
        $t = $Target
        if ($t -eq "") { $t = "all" }
        Test-DataVolume
        Start-Services $t
        Show-Endpoints
    }
    "all" {
        Test-DataVolume
        Start-Services "all"
        Show-Endpoints
    }
    "backend" {
        Test-DataVolume
        Start-Services "backend"
        Show-Endpoints
    }
    "frontend" {
        Test-DataVolume
        Start-Services "frontend"
        Show-Endpoints
    }
    "stop" {
        $svcs = Get-ServiceList $Target
        Write-Host "[start] stopping: $($svcs -join ' ')"
        Invoke-Compose (@("stop") + $svcs)
        Write-Host "[start] stopped (containers and data volumes preserved)."
    }
    "down" {
        Write-Host "[start] removing containers/network (data volumes preserved) ..."
        Invoke-Compose @("down", "--remove-orphans")
        Write-Host "[start] down complete. Data volumes thunder_data / thunder_artifacts are preserved."
    }
    "restart" {
        $svcs = Get-ServiceList $Target
        Write-Host "[start] restarting: $($svcs -join ' ')"
        Invoke-Compose (@("restart") + $svcs)
        if ($svcs -contains "backend") {
            if (-not (Wait-Http "$BackendUrl/api/health" "backend" 120)) { $script:HealthFailed = $true }
        }
        if ($svcs -contains "frontend") {
            if (-not (Wait-Http "$FrontendUrl/healthz" "frontend" 120)) { $script:HealthFailed = $true }
        }
        Invoke-Compose @("ps", "backend", "frontend")
        Show-Endpoints
    }
    "status" {
        Invoke-Compose @("ps", "-a")
        Write-Host ""
        $bh = "DOWN"
        $fh = "DOWN"
        if (Test-Url "$BackendUrl/api/health") { $bh = "UP" }
        if (Test-Url "$FrontendUrl/healthz") { $fh = "UP" }
        Write-Host "[start] backend  health: $bh  ($BackendUrl/api/health)"
        Write-Host "[start] frontend health: $fh  ($FrontendUrl/)"
        Write-Host "[start] release=$ReleaseValue  data_volume=thunder_data  artifacts_volume=thunder_artifacts"
    }
    "logs" {
        $svcs = Get-ServiceList $Target
        & docker @ComposeBase logs -f --tail 200 @svcs
        exit $LASTEXITCODE
    }
    "rebuild" {
        $svcs = Get-ServiceList $Target
        Write-Host "[start] rebuilding images without cache: $($svcs -join ' ')"
        Invoke-Compose (@("build", "--no-cache") + $svcs)
        Test-DataVolume
        Start-Services $Target
        Show-Endpoints
    }
    "reset" {
        if (-not $Yes) {
            Write-Host "[start] WARNING: this removes containers, network AND data volumes (thunder_data, thunder_artifacts, thunder_figures)." -ForegroundColor Yellow
            $answer = Read-Host "Type YES to continue"
            if ($answer -ne "YES") {
                Write-Host "[start] aborted; nothing was removed."
                exit 0
            }
        }
        Write-Host "[start] removing containers and data volumes ..."
        Invoke-Compose @("down", "-v", "--remove-orphans")
        Write-Host "[start] reset complete. Run setup.bat again before starting."
    }
    default {
        Fail "Unknown action: $Action (use --help)"
    }
}

if ($script:HealthFailed) {
    Write-Host "[start] ERROR: service health check failed. Containers may still be running; inspect with 'start.bat logs'." -ForegroundColor Red
    exit 1
}
