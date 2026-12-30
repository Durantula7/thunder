#requires -Version 5.1
# Thunder Docker one-time setup: build images, import raw CSV data into Docker volumes,
# optionally train B pipeline, import/release prebuilt artifacts.
# Invoked by setup.bat. Keep this file ASCII-only for Windows PowerShell 5.1 compatibility.

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot
$script:EnvFile = Join-Path $RepoRoot ".env.docker"
$script:EnvExample = Join-Path $RepoRoot "docker\.env.example"
$RawFiles = @(
    "lightning_points_202606.csv",
    "weather_1h_2km.csv",
    "grid_2km.csv",
    "faults.csv",
    "lines.csv",
    "towers.csv",
    "measures_library.csv",
    "regulations_index.csv"
)

function Show-Usage {
    Write-Host @"
Thunder Docker setup (B data + runtime images)

Usage:
  setup.bat [options]

Options:
  --data-dir <path>      Directory containing the 8 raw CSV files (read-only mount).
                         If omitted, auto-detect THUNDER_RAW_DATA_DIR, .\data\raw,
                         or sibling folders containing lightning_points_202606.csv.
  --train                Run full B pipeline (M1+M2+M3) inside the container and
                         publish artifacts/<release>/. CPU-only training may take
                         15-25 minutes. Without --train, data + v0-data are imported
                         and prebuilt artifacts/<release>/ in .\artifacts are copied
                         into the Docker volume if present.
  --release <version>    Release version (default from .env.docker / 202606-v1).
  --steps <n>            Training steps per epoch when --train is used (default 956).
  --backend-port <port>  Host port for backend (default 8000).
  --frontend-port <port> Host port for frontend (default 8080).
  --no-build             Skip docker compose build.
  --rebuild              Rebuild images with --no-cache.
  --help                 Show this help.

Examples:
  setup.bat
  setup.bat --data-dir "D:\course\02_raw_data"
  setup.bat --data-dir "D:\course\02_raw_data" --train --rebuild

Notes:
  * No MySQL is used by this project. Data lives in Parquet / DuckDB / .npy files
    inside Docker named volumes thunder_data and thunder_artifacts.
  * Default setup writes reports to volumes (thunder_results_store, thunder_figures_store)
    and keeps git-tracked results/ and figures/ untouched; --train writes them back.
  * Raw CSV data is mounted read-only and never baked into images or committed.
  * After setup succeeds, run:  start.bat up
"@
}

function Fail([string]$Message) {
    Write-Host "[setup] ERROR: $Message" -ForegroundColor Red
    exit 1
}

$DataDir = ""
$Train = $false
$NoBuild = $false
$Rebuild = $false
$Release = ""
$BackendPort = 0
$FrontendPort = 0
$TrainSteps = 0
$Help = $false

$argv = @($args)
for ($i = 0; $i -lt $argv.Count; $i++) {
    $a = [string]$argv[$i]
    if ($a -eq "--help" -or $a -eq "-h") {
        $Help = $true
    }
    elseif ($a -eq "--data-dir") {
        if ($i + 1 -ge $argv.Count) { Fail "--data-dir requires a path" }
        $i++
        $DataDir = [string]$argv[$i]
    }
    elseif ($a -eq "--train") {
        $Train = $true
    }
    elseif ($a -eq "--no-build") {
        $NoBuild = $true
    }
    elseif ($a -eq "--rebuild") {
        $Rebuild = $true
    }
    elseif ($a -eq "--release") {
        if ($i + 1 -ge $argv.Count) { Fail "--release requires a version" }
        $i++
        $Release = [string]$argv[$i]
    }
    elseif ($a -eq "--steps") {
        if ($i + 1 -ge $argv.Count) { Fail "--steps requires a number" }
        $i++
        try { $TrainSteps = [int]::Parse([string]$argv[$i]) } catch { Fail "--steps must be an integer" }
        if ($TrainSteps -lt 1) { Fail "--steps must be >= 1" }
    }
    elseif ($a -eq "--backend-port") {
        if ($i + 1 -ge $argv.Count) { Fail "--backend-port requires a port" }
        $i++
        try { $BackendPort = [int]::Parse([string]$argv[$i]) } catch { Fail "--backend-port must be an integer" }
    }
    elseif ($a -eq "--frontend-port") {
        if ($i + 1 -ge $argv.Count) { Fail "--frontend-port requires a port" }
        $i++
        try { $FrontendPort = [int]::Parse([string]$argv[$i]) } catch { Fail "--frontend-port must be an integer" }
    }
    else {
        Fail "Unknown argument: $a (use --help)"
    }
}

if ($Help) {
    Show-Usage
    exit 0
}

if ($BackendPort -ne 0 -and ($BackendPort -lt 1 -or $BackendPort -gt 65535)) { Fail "--backend-port out of range" }
if ($FrontendPort -ne 0 -and ($FrontendPort -lt 1 -or $FrontendPort -gt 65535)) { Fail "--frontend-port out of range" }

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

function Initialize-EnvFile {
    if (-not (Test-Path -LiteralPath $script:EnvFile)) {
        Copy-Item -LiteralPath $script:EnvExample -Destination $script:EnvFile
        Write-Host "[setup] created .env.docker from docker/.env.example"
    }
}

function Get-EnvLines {
    if (Test-Path -LiteralPath $script:EnvFile) {
        return @(Get-Content -LiteralPath $script:EnvFile -Encoding UTF8)
    }
    return @()
}

function Get-EnvValue([string]$Key, [string]$Default) {
    foreach ($line in (Get-EnvLines)) {
        if ($line -match ("^\s*" + [regex]::Escape($Key) + "=(.*)$")) {
            $v = $Matches[1].Trim()
            if ($v -ne "") { return $v }
        }
    }
    return $Default
}

function Set-EnvValue([string]$Key, [string]$Value) {
    $lines = New-Object System.Collections.Generic.List[string]
    $found = $false
    foreach ($line in (Get-EnvLines)) {
        if ($line -match ("^\s*" + [regex]::Escape($Key) + "=")) {
            $lines.Add("$Key=$Value")
            $found = $true
        } else {
            $lines.Add($line)
        }
    }
    if (-not $found) { $lines.Add("$Key=$Value") }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines($script:EnvFile, $lines.ToArray(), $utf8NoBom)
}

Initialize-EnvFile
if ($Release -ne "") { Set-EnvValue "RELEASE_VERSION" $Release }
if ($BackendPort -ne 0) { Set-EnvValue "BACKEND_PORT" ([string]$BackendPort) }
if ($FrontendPort -ne 0) { Set-EnvValue "FRONTEND_PORT" ([string]$FrontendPort) }
if ($TrainSteps -ne 0) { Set-EnvValue "B_TRAIN_STEPS" ([string]$TrainSteps) }

$ReleaseValue = Get-EnvValue "RELEASE_VERSION" "202606-v1"
$BackendPortValue = Get-EnvValue "BACKEND_PORT" "8000"
$FrontendPortValue = Get-EnvValue "FRONTEND_PORT" "8080"
Write-Host "[setup] config: release=$ReleaseValue backend_port=$BackendPortValue frontend_port=$FrontendPortValue train=$Train"

function Test-RawDir([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { return $false }
    foreach ($f in $RawFiles) {
        if (-not (Test-Path -LiteralPath (Join-Path $Path $f) -PathType Leaf)) { return $false }
    }
    return $true
}

$resolvedDataDir = $null
if ($DataDir -ne "") {
    if (Test-RawDir $DataDir) {
        $resolvedDataDir = (Resolve-Path -LiteralPath $DataDir).Path
    } else {
        Fail "Data dir does not contain all 8 required CSV files: $DataDir"
    }
} else {
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($env:THUNDER_RAW_DATA_DIR) { $candidates.Add($env:THUNDER_RAW_DATA_DIR) }
    $candidates.Add((Join-Path $RepoRoot "data\raw"))
    $parent = Split-Path $RepoRoot -Parent
    if (Test-Path -LiteralPath $parent -PathType Container) {
        Get-ChildItem -LiteralPath $parent -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            $candidates.Add($_.FullName)
            Get-ChildItem -LiteralPath $_.FullName -Directory -ErrorAction SilentlyContinue | ForEach-Object {
                $candidates.Add($_.FullName)
            }
        }
    }
    foreach ($cand in $candidates) {
        if (Test-RawDir $cand) {
            $resolvedDataDir = (Resolve-Path -LiteralPath $cand).Path
            break
        }
    }
    if (-not $resolvedDataDir) {
        Fail "Raw CSV directory not found automatically. Pass --data-dir <path> containing the 8 CSV files."
    }
}
Write-Host "[setup] raw data dir (read-only mount): $resolvedDataDir"

$ComposeBase = @("compose", "--env-file", ".env.docker")

if (-not $NoBuild) {
    Write-Host "[setup] building Docker images backend, frontend, data (first build can take several minutes) ..."
    $buildArgs = @()
    if ($Rebuild) { $buildArgs += "--no-cache" }
    $buildArgs += @("backend", "frontend", "setup")
    & docker @ComposeBase build @buildArgs
    if ($LASTEXITCODE -ne 0) { Fail "docker compose build failed (exit $LASTEXITCODE)" }
}

$trainFlag = "0"
if ($Train) { $trainFlag = "1" }
Write-Host "[setup] running one-shot setup container (import data into Docker volumes) ..."
if ($Train) {
    Write-Host "[setup] --train enabled: full B pipeline will run inside the container; CPU training may take 15-25 minutes."
}
$volumeArg = "${resolvedDataDir}:/raw:ro"
$runArgs = @("compose", "--env-file", ".env.docker", "run", "--rm", "-v", $volumeArg, "-e", "TRAIN_IN_SETUP=$trainFlag")
if ($Train) {
    # With --train, write reports/figures back to host results/ and figures/.
    $hostResults = Join-Path $RepoRoot "results"
    $hostFigures = Join-Path $RepoRoot "figures"
    if (-not (Test-Path -LiteralPath $hostResults)) { New-Item -ItemType Directory -Path $hostResults | Out-Null }
    if (-not (Test-Path -LiteralPath $hostFigures)) { New-Item -ItemType Directory -Path $hostFigures | Out-Null }
    $runArgs += @("-v", "${hostResults}:/app/host_results", "-v", "${hostFigures}:/app/host_figures")
    $runArgs += @("-e", "THUNDER_RESULTS_DIR=/app/host_results", "-e", "THUNDER_FIGURES_DIR=/app/host_figures")
}
$runArgs += "setup"
& docker @runArgs
if ($LASTEXITCODE -ne 0) { Fail "setup container failed (exit $LASTEXITCODE)" }

Write-Host ""
Write-Host "[setup] SUCCESS. Docker volumes now contain the imported data:"
Write-Host "  thunder_data       -> /app/data       (DuckDB + processed arrays + labels)"
Write-Host "  thunder_artifacts  -> /app/artifacts  (events/tables + predictions/labels/manifest if release present)"
Write-Host "  thunder_figures    -> /app/runtime_figures"
Write-Host ""
Write-Host "[setup] Release: $ReleaseValue"
Write-Host "[setup] Next step: start.bat up"
Write-Host "        Frontend: http://127.0.0.1:$FrontendPortValue/"
Write-Host "        Backend : http://127.0.0.1:$BackendPortValue/api/health"
Write-Host "        Swagger : http://127.0.0.1:$BackendPortValue/docs"
