<#
.SYNOPSIS
    某地区 10 kV 配电网雷电风险预测与雷电智能体综合项目 — Windows 一键启动脚本

.DESCRIPTION
    自动完成环境自检（.env、uv / Python 3.11 .venv、前端 dashboard 构建、发布包审计绑定、端口占用检测），
    一键启动正式 1.1.0 全栈服务（或 Docker 容器 / A 侧 8070 预览 / 健康核验），并在就绪后自动打开浏览器。

.EXAMPLE
    .\start.ps1
    一键自检并启动正式 1.1.0 全栈服务（http://127.0.0.1:8000/）

.EXAMPLE
    .\start.ps1 -Port 8080 -NoBrowser
    使用 8080 端口启动正式服务且不自动弹窗打开浏览器

.EXAMPLE
    .\start.ps1 -BuildFrontend
    强制重新编译前端 dashboard 后启动正式服务

.EXAMPLE
    .\start.ps1 -Mode docker
    通过 Docker Compose 构建并后台启动容器服务

.EXAMPLE
    .\start.ps1 -Mode preview
    启动 A 侧 8070 端口独立 CSV 实况与 SSE 预览服务

.EXAMPLE
    .\start.ps1 -Mode check
    仅执行环境与发布包/实况数据完整性核验（不启动 Web 服务）
#>
[CmdletBinding()]
param(
    [ValidateSet('server', 'docker', 'preview', 'check')]
    [string]$Mode = 'server',

    [string]$HostAddr = '127.0.0.1',

    [int]$Port = 0,

    [switch]$BuildFrontend,

    [switch]$SyncDeps,

    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Write-Ok([string]$Message) {
    Write-Host "  [OK] $Message" -ForegroundColor Green
}

function Write-Warn([string]$Message) {
    Write-Host "  [提示] $Message" -ForegroundColor Yellow
}

function Write-Fail([string]$Message) {
    Write-Host "`n  [错误] $Message" -ForegroundColor Red
}

function Get-DotEnvMap([string]$EnvFile) {
    $map = @{}
    if (!(Test-Path -LiteralPath $EnvFile)) {
        return $map
    }
    foreach ($line in Get-Content -LiteralPath $EnvFile -Encoding UTF8) {
        $trimmed = $line.Trim()
        if (!$trimmed -or $trimmed.StartsWith('#')) { continue }
        $idx = $trimmed.IndexOf('=')
        if ($idx -lt 1) { continue }
        $k = $trimmed.Substring(0, $idx).Trim()
        $v = $trimmed.Substring($idx + 1).Trim()
        if (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'"))) {
            if ($v.Length -ge 2) { $v = $v.Substring(1, $v.Length - 2) }
        }
        $map[$k] = $v
    }
    return $map
}

function Get-ConfigValue([hashtable]$EnvMap, [string]$Key, [string]$DefaultValue = '') {
    $procVal = [Environment]::GetEnvironmentVariable($Key)
    if (![string]::IsNullOrWhiteSpace($procVal)) {
        return $procVal.Trim()
    }
    if ($EnvMap.ContainsKey($Key) -and ![string]::IsNullOrWhiteSpace($EnvMap[$Key])) {
        return $EnvMap[$Key].Trim()
    }
    return $DefaultValue
}

function Resolve-ProjectPath([string]$BaseDir, [string]$TargetPath) {
    if ([System.IO.Path]::IsPathRooted($TargetPath)) {
        return [System.IO.Path]::GetFullPath($TargetPath)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $BaseDir $TargetPath))
}

function Assert-PortAvailable([int]$TargetPort) {
    $conns = Get-NetTCPConnection -LocalPort $TargetPort -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
        $details = foreach ($p in $pids) {
            $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
            if ($proc) { "$($proc.ProcessName) (PID=$p)" } else { "PID=$p" }
        }
        Write-Fail "端口 $TargetPort 已被占用：$($details -join ', ')"
        Write-Host "  可改用其他端口（如 .\start.ps1 -Port 8001），或停止占用进程：Stop-Process -Id $($pids[0]) -Force" -ForegroundColor Yellow
        exit 1
    }
}

function Start-BrowserWhenReady([string]$HealthUrl, [string]$TargetUrl) {
    $watcher = @"
`$deadline = (Get-Date).AddSeconds(45)
while ((Get-Date) -lt `$deadline) {
    try {
        `$resp = Invoke-WebRequest -Uri '$HealthUrl' -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if (`$resp.StatusCode -ge 200 -and `$resp.StatusCode -lt 500) {
            Start-Process '$TargetUrl'
            exit 0
        }
    } catch {}
    Start-Sleep -Milliseconds 500
}
"@
    $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($watcher))
    Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encoded) | Out-Null
}

# 1. 定位仓库根目录并补充 uv 默认安装路径
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location -LiteralPath $RepoRoot

$UvBinDir = Join-Path $HOME '.local\bin'
if ((Test-Path -LiteralPath $UvBinDir) -and ($env:PATH -notlike "*$UvBinDir*")) {
    $env:PATH = "$UvBinDir;$env:PATH"
}

Write-Host "================================================================" -ForegroundColor DarkCyan
Write-Host "  10 kV 配电网雷电风险预测与雷电智能体系统 · 一键启动器 (Mode=$Mode)" -ForegroundColor White
Write-Host "  项目目录: $RepoRoot" -ForegroundColor DarkGray
Write-Host "================================================================" -ForegroundColor DarkCyan

# 2. 检查/初始化 .env
Write-Step "检查环境配置文件 (.env)"
$EnvPath = Join-Path $RepoRoot '.env'
$EnvExamplePath = Join-Path $RepoRoot '.env.example'
if (!(Test-Path -LiteralPath $EnvPath)) {
    if (Test-Path -LiteralPath $EnvExamplePath) {
        Copy-Item -LiteralPath $EnvExamplePath -Destination $EnvPath
        Write-Warn "未检测到 .env，已自动从 .env.example 生成默认配置。"
    } else {
        Write-Fail "缺少 .env 与 .env.example，请确认仓库完整性。"
        exit 1
    }
} else {
    Write-Ok ".env 已就绪"
}

$EnvMap = Get-DotEnvMap -EnvFile $EnvPath
if ($Port -le 0) {
    if ($Mode -eq 'preview') {
        $Port = 8070
    } else {
        $cfgPort = Get-ConfigValue -EnvMap $EnvMap -Key 'APP_PORT' -DefaultValue '8000'
        if (![int]::TryParse($cfgPort, [ref]$Port) -or $Port -le 0) {
            $Port = 8000
        }
    }
}
$BrowserHost = if ($HostAddr -eq '0.0.0.0') { '127.0.0.1' } else { $HostAddr }

# 3. Docker 模式独立分支
if ($Mode -eq 'docker') {
    Write-Step "检查 Docker 环境并启动容器服务"
    if (!(Get-Command docker -ErrorAction SilentlyContinue)) {
        Write-Fail "未检测到 docker 命令，请先安装 Docker Desktop。"
        exit 1
    }
    docker info *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "Docker Desktop 守护进程未运行，请先启动 Docker Desktop 后重试。"
        exit 1
    }
    $RuntimeDir = Join-Path (Resolve-ProjectPath -BaseDir $RepoRoot -TargetPath (Get-ConfigValue -EnvMap $EnvMap -Key 'THUNDER_RESULTS_DIR' -DefaultValue 'results')) 'runtime'
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

    $env:APP_PORT = "$Port"
    $rawRelease = Get-ConfigValue -EnvMap $EnvMap -Key 'LIGHTNING_RELEASE' -DefaultValue '202606-v2'
    $env:LIGHTNING_RELEASE = [System.IO.Path]::GetFileName($rawRelease.TrimEnd('/', '\'))

    docker compose -f deploy/compose.yaml up -d --build
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "Docker Compose 构建或启动失败。"
        exit $LASTEXITCODE
    }
    docker compose -f deploy/compose.yaml ps
    $AppUrl = "http://${BrowserHost}:${Port}/"
    if (!$NoBrowser) {
        Start-BrowserWhenReady -HealthUrl "${AppUrl}api/health" -TargetUrl $AppUrl
    }
    Write-Ok "容器已在后台启动！访问地址: $AppUrl"
    Write-Host "  查看日志: docker compose -f deploy/compose.yaml logs -f app" -ForegroundColor DarkGray
    Write-Host "  停止容器: docker compose -f deploy/compose.yaml down" -ForegroundColor DarkGray
    exit 0
}

# 4. 检查/初始化 Python 虚拟环境 (.venv)
Write-Step "检查 Python 虚拟环境 (.venv)"
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$UvCmd = Get-Command uv -ErrorAction SilentlyContinue

if (!(Test-Path -LiteralPath $VenvPython) -or $SyncDeps) {
    if ($UvCmd) {
        if (!(Test-Path -LiteralPath $VenvPython)) {
            Write-Warn "未检测到 .venv，正在通过 uv 创建 Python 3.11 隔离环境..."
            uv venv --python 3.11 .venv
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        Write-Warn "正在按 deploy/constraints-py311.txt 同步锁定依赖..."
        uv pip install --python .venv -c deploy/constraints-py311.txt -e ".[m6,dev]"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Warn "未检测到 uv，回退使用系统 Python 初始化 .venv..."
        if (!(Test-Path -LiteralPath $VenvPython)) {
            $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
            if ($PyLauncher) {
                py -3.11 -m venv .venv
                if ($LASTEXITCODE -ne 0) { py -m venv .venv }
            } else {
                python -m venv .venv
            }
            if (!(Test-Path -LiteralPath $VenvPython)) {
                Write-Fail "创建 .venv 失败，请先安装 Python 3.11+ 或 uv。"
                exit 1
            }
        }
        $pyVer = & $VenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
        if ($pyVer -eq '3.11') {
            & $VenvPython -m pip install -c deploy/constraints-py311.txt -e ".[m6,dev]"
        } else {
            & $VenvPython -m pip install -e ".[m6,dev]"
        }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
$PyVersionText = (& $VenvPython --version) 2>&1
Write-Ok "Python 环境已就绪 ($PyVersionText)"

# 5. check 模式仅执行数据与组件核验
if ($Mode -eq 'check') {
    Write-Step "执行发布包与实况数据健康核验 (server.release check)"
    & $VenvPython -X utf8 -m server.release check
    exit $LASTEXITCODE
}

# 6. 检查/构建前端大屏静态资源
Write-Step "检查前端大屏构建产物 (dashboard/assets)"
$VersionJson = Join-Path $RepoRoot 'dashboard\assets\version.json'
if (!(Test-Path -LiteralPath $VersionJson) -or $BuildFrontend) {
    if (!(Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Fail "未检测到 npm，请先安装 Node.js 22+ 后重试。"
        exit 1
    }
    $NodeModules = Join-Path $RepoRoot 'dashboard\node_modules'
    if (!(Test-Path -LiteralPath $NodeModules)) {
        Write-Warn "首次安装前端依赖 (npm --prefix dashboard ci)..."
        npm --prefix dashboard ci
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Warn "正在构建前端大屏静态资源 (npm --prefix dashboard run build)..."
    npm --prefix dashboard run build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Ok "前端大屏静态资源已就绪 (dashboard/assets/version.json)"

# 7. A 侧独立预览模式 (8070)
if ($Mode -eq 'preview') {
    Assert-PortAvailable -TargetPort $Port
    $RawCfg = Get-ConfigValue -EnvMap $EnvMap -Key 'THUNDER_RAW_DATA_DIR' -DefaultValue './data/raw'
    $RawDir = Resolve-ProjectPath -BaseDir $RepoRoot -TargetPath $RawCfg
    if (!(Test-Path -LiteralPath (Join-Path $RawDir 'lightning_points_202606.csv'))) {
        Write-Fail "A 侧预览需要原始 CSV，但在 $RawDir 下未找到 lightning_points_202606.csv。"
        exit 1
    }
    $env:THUNDER_RAW_DATA_DIR = $RawDir
    $env:APP_PORT = "$Port"
    $PreviewUrl = "http://127.0.0.1:${Port}/"
    Write-Step "启动 A 侧本地实况与 SSE 预览服务 -> $PreviewUrl"
    if (!$NoBrowser) {
        Start-BrowserWhenReady -HealthUrl "${PreviewUrl}api/meta" -TargetUrl $PreviewUrl
    }
    & $VenvPython -X utf8 dashboard/serve.py
    exit $LASTEXITCODE
}

# 8. 正式 1.1.0 全栈一体化服务 (server.main:app)
Write-Step "检查数据源、审计绑定与监听端口"
Assert-PortAvailable -TargetPort $Port

$ArtifactsCfg = Get-ConfigValue -EnvMap $EnvMap -Key 'THUNDER_ARTIFACTS_DIR' -DefaultValue 'artifacts'
$ArtifactsRoot = Resolve-ProjectPath -BaseDir $RepoRoot -TargetPath $ArtifactsCfg
$ReleaseCfg = Get-ConfigValue -EnvMap $EnvMap -Key 'LIGHTNING_RELEASE' -DefaultValue 'artifacts/202606-v2'
$ReleaseVersion = [System.IO.Path]::GetFileName($ReleaseCfg.TrimEnd('/', '\'))
$ReleaseDir = Join-Path $ArtifactsRoot $ReleaseVersion

$ResultsCfg = Get-ConfigValue -EnvMap $EnvMap -Key 'THUNDER_RESULTS_DIR' -DefaultValue 'results'
$ResultsRoot = Resolve-ProjectPath -BaseDir $RepoRoot -TargetPath $ResultsCfg
$AuditCfg = Get-ConfigValue -EnvMap $EnvMap -Key 'THUNDER_AUDIT_DIR' -DefaultValue 'results'
$AuditSource = Resolve-ProjectPath -BaseDir $RepoRoot -TargetPath $AuditCfg

$RawCfg = Get-ConfigValue -EnvMap $EnvMap -Key 'THUNDER_RAW_DATA_DIR' -DefaultValue './data/raw'
$RawDir = Resolve-ProjectPath -BaseDir $RepoRoot -TargetPath $RawCfg
$PlannerMode = Get-ConfigValue -EnvMap $EnvMap -Key 'PLANNER' -DefaultValue 'rule'

if (Test-Path -LiteralPath (Join-Path $ReleaseDir 'manifest.json')) {
    Write-Ok "数据模式: 完整发布包模式 ($ReleaseVersion)"
    $AuditBindingFile = Join-Path $ResultsRoot "runtime\audit\${ReleaseVersion}.json"
    if (!(Test-Path -LiteralPath $AuditBindingFile) -and (Test-Path -LiteralPath (Join-Path $AuditSource 'data_quality.json'))) {
        Write-Warn "首次检测到发布包 $ReleaseVersion 尚未绑定审计源，正在自动绑定..."
        & $VenvPython -X utf8 -m server.release bind-audit --version $ReleaseVersion --source $AuditSource
        if ($LASTEXITCODE -eq 0) {
            Write-Ok "同版审计指标绑定成功"
        } else {
            Write-Warn "审计自动绑定未成功（服务仍可正常提供实况与预测）。"
        }
    }
} elseif (Test-Path -LiteralPath (Join-Path $RawDir 'lightning_points_202606.csv')) {
    Write-Warn "数据模式: CSV 实况回退模式 ($RawDir) — 未检测到 $ReleaseVersion 发布包，预测与预测报告暂不可用"
} else {
    Write-Warn "数据模式: 无数据诊断模式 — 未检测到发布包与原始 CSV，仅开放 /docs 与 /api/health"
}

$BaseUrl = "http://${BrowserHost}:${Port}"
Write-Host "`n----------------------------------------------------------------" -ForegroundColor DarkGreen
Write-Host "  正在启动 1.1.0 正式全栈服务 (单进程同源托管大屏 + API + 智能体)" -ForegroundColor Green
Write-Host "  - 大屏与智能研判 : $BaseUrl/" -ForegroundColor White
Write-Host "  - 健康状态检查   : $BaseUrl/api/health" -ForegroundColor Gray
Write-Host "  - OpenAPI 文档   : $BaseUrl/docs" -ForegroundColor Gray
Write-Host "  - 智能体规划模式 : $PlannerMode" -ForegroundColor Gray
Write-Host "  (首次加载约 3~5 秒校验数据指纹，按 Ctrl+C 停止服务)" -ForegroundColor DarkGray
Write-Host "----------------------------------------------------------------`n" -ForegroundColor DarkGreen

if (!$NoBrowser) {
    Start-BrowserWhenReady -HealthUrl "$BaseUrl/api/health" -TargetUrl "$BaseUrl/"
}

& $VenvPython -X utf8 -m uvicorn server.main:app --host $HostAddr --port $Port --workers 1 --no-access-log
exit $LASTEXITCODE
