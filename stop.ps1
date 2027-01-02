<#
.SYNOPSIS
    某地区 10 kV 配电网雷电风险预测与雷电智能体综合项目 — Windows 一键关闭脚本

.DESCRIPTION
    精准识别并安全关闭本项目启动的所有本地服务进程（1.1.0 正式服务、A 侧 8070 预览服务、旧版 Mock 网关、
    前端 vite watch 监听进程、start.bat/start.ps1 启动包装窗口）以及 Docker Compose 容器，
    保护非本项目的其他进程不被误杀，并确认端口释放。

.EXAMPLE
    .\stop.ps1
    一键关闭本项目的全部本地服务与 Docker 容器（默认 Mode=all）

.EXAMPLE
    .\stop.ps1 -Mode local
    仅关闭本地 Python / Node 服务进程，不操作 Docker 容器

.EXAMPLE
    .\stop.ps1 -Mode docker
    仅停止并移除本项目的 Docker Compose 容器

.EXAMPLE
    .\stop.ps1 -Port 8080
    额外检查并关闭指定自定义端口上的本项目服务

.EXAMPLE
    .\stop.ps1 -ForcePort
    强制释放目标端口（即使占用该端口的进程不属于本项目目录）
#>
[CmdletBinding()]
param(
    [ValidateSet('all', 'local', 'docker')]
    [string]$Mode = 'all',

    [int]$Port = 0,

    [switch]$ForcePort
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

function Get-DotEnvMap([string]$EnvFile) {
    $map = @{}
    if (!(Test-Path -LiteralPath $EnvFile)) { return $map }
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

$RepoRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Definition))
$OuterRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $RepoRoot))
Set-Location -LiteralPath $RepoRoot

Write-Host "================================================================" -ForegroundColor DarkCyan
Write-Host "  10 kV 配电网雷电风险预测与雷电智能体系统 · 一键关闭器 (Mode=$Mode)" -ForegroundColor White
Write-Host "  项目目录: $RepoRoot" -ForegroundColor DarkGray
Write-Host "================================================================" -ForegroundColor DarkCyan

$EnvMap = Get-DotEnvMap -EnvFile (Join-Path $RepoRoot '.env')
$CfgPort = 8000
if ($EnvMap.ContainsKey('APP_PORT')) {
    [void][int]::TryParse($EnvMap['APP_PORT'], [ref]$CfgPort)
}
if ($CfgPort -le 0) { $CfgPort = 8000 }

$CheckPorts = [System.Collections.Generic.HashSet[int]]::new()
[void]$CheckPorts.Add($CfgPort)
[void]$CheckPorts.Add(8000)
[void]$CheckPorts.Add(8070)
if ($Port -gt 0) { [void]$CheckPorts.Add($Port) }

$StoppedAnything = $false

# 1. 关闭本地服务与启动器包装进程
if ($Mode -in @('all', 'local')) {
    Write-Step "扫描本项目本地运行进程与监听端口 ($($CheckPorts -join ', '))"

    $AllProcs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
    $ProcById = @{}
    foreach ($p in $AllProcs) {
        $ProcById[[int]$p.ProcessId] = $p
    }

    # 保护当前 stop 脚本自身及其祖先终端链（IDE / Windows Terminal / 当前 shell）不被误关
    $ProtectedPids = [System.Collections.Generic.HashSet[int]]::new()
    $cur = [int]$PID
    while ($cur -gt 0 -and !$ProtectedPids.Contains($cur)) {
        [void]$ProtectedPids.Add($cur)
        if ($ProcById.ContainsKey($cur)) {
            $cur = [int]$ProcById[$cur].ParentProcessId
        } else {
            break
        }
    }

    $WrapperTargets = [System.Collections.Generic.List[object]]::new()
    $ServiceTargets = [System.Collections.Generic.List[object]]::new()
    $TargetPidSet = [System.Collections.Generic.HashSet[int]]::new()

    $RepoEsc = [regex]::Escape($RepoRoot)
    $OuterStartPs1Esc = [regex]::Escape((Join-Path $OuterRoot 'start.ps1'))
    $OuterStartBatEsc = [regex]::Escape((Join-Path $OuterRoot 'start.bat'))
    $InnerStartPs1Esc = [regex]::Escape((Join-Path $RepoRoot 'start.ps1'))
    $InnerStartBatEsc = [regex]::Escape((Join-Path $RepoRoot 'start.bat'))

    foreach ($p in $AllProcs) {
        $pidInt = [int]$p.ProcessId
        if ($ProtectedPids.Contains($pidInt)) { continue }

        $name = [string]$p.Name
        $exe = [string]$p.ExecutablePath
        $cmd = [string]$p.CommandLine

        # 识别 start.bat / start.ps1 启动包装进程（先关包装器，避免 cmd 停在 pause）
        if ($name -match '^(powershell|pwsh|cmd)(\.exe)?$') {
            if ($cmd -match "$InnerStartPs1Esc|$InnerStartBatEsc|$OuterStartPs1Esc|$OuterStartBatEsc") {
                if ($TargetPidSet.Add($pidInt)) {
                    $WrapperTargets.Add($p)
                }
                continue
            }
        }

        # 识别本项目虚拟环境或入口命令启动的 Python / Uvicorn / Node(Vite watch) 进程
        if ($name -match '^(python|pythonw|uvicorn|node)(\.exe)?$') {
            $inRepoExe = $exe -and $exe.StartsWith($RepoRoot, [System.StringComparison]::OrdinalIgnoreCase)
            $inRepoCmd = $cmd -match $RepoEsc
            $isKnownEntry = $cmd -match 'server\.main:app|backend\.app:app|dashboard[\\/]serve\.py'
            $isDashboardNode = ($name -match '^node(\.exe)?$') -and $inRepoCmd -and ($cmd -match 'vite|sync-review')

            if ($inRepoExe -or $isKnownEntry -or $isDashboardNode -or (($name -notmatch '^node') -and $inRepoCmd)) {
                if ($TargetPidSet.Add($pidInt)) {
                    $ServiceTargets.Add($p)
                }
            }
        }
    }

    # 补充扫描目标监听端口
    foreach ($chkPort in $CheckPorts) {
        $conns = Get-NetTCPConnection -LocalPort $chkPort -State Listen -ErrorAction SilentlyContinue
        if (!$conns) { continue }
        $portPids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($portPid in $portPids) {
            $pidInt = [int]$portPid
            if ($pidInt -le 4 -or $ProtectedPids.Contains($pidInt) -or $TargetPidSet.Contains($pidInt)) { continue }
            $procInfo = if ($ProcById.ContainsKey($pidInt)) { $ProcById[$pidInt] } else { $null }
            $procLabel = if ($procInfo) { "$($procInfo.Name) (PID=$pidInt)" } else { "PID=$pidInt" }

            if ($ForcePort) {
                if ($TargetPidSet.Add($pidInt)) {
                    if ($procInfo) {
                        $ServiceTargets.Add($procInfo)
                    } else {
                        $ServiceTargets.Add([pscustomobject]@{ ProcessId = $pidInt; Name = 'Unknown'; CommandLine = "Port $chkPort listener" })
                    }
                }
            } else {
                Write-Warn "端口 $chkPort 上存在非本项目进程: $procLabel，为安全起见未自动终止（如需强制释放请加 -ForcePort）。"
            }
        }
    }

    # 若服务进程的父进程是 start.bat / start.ps1 的外层 cmd，也一并纳入 WrapperTargets 防止残留黑框
    foreach ($svc in @($ServiceTargets) + @($WrapperTargets)) {
        $parentId = [int]$svc.ParentProcessId
        while ($parentId -gt 0 -and !$ProtectedPids.Contains($parentId) -and $ProcById.ContainsKey($parentId)) {
            $parentProc = $ProcById[$parentId]
            if ($parentProc.Name -match '^(cmd|powershell|pwsh)(\.exe)?$' -and ([string]$parentProc.CommandLine -match 'start\.(bat|ps1)')) {
                if ($TargetPidSet.Add($parentId)) {
                    $WrapperTargets.Insert(0, $parentProc)
                }
                $parentId = [int]$parentProc.ParentProcessId
            } else {
                break
            }
        }
    }

    $OrderedTargets = @($WrapperTargets) + @($ServiceTargets)
    if ($OrderedTargets.Count -gt 0) {
        foreach ($target in $OrderedTargets) {
            $tPid = [int]$target.ProcessId
            $live = Get-Process -Id $tPid -ErrorAction SilentlyContinue
            if (!$live) { continue }
            $shortCmd = ([string]$target.CommandLine).Trim()
            if ($shortCmd.Length -gt 90) { $shortCmd = $shortCmd.Substring(0, 87) + '...' }
            Stop-Process -Id $tPid -Force -ErrorAction SilentlyContinue
            Write-Ok "已停止进程: $($target.Name) (PID=$tPid)  $shortCmd"
            $StoppedAnything = $true
        }

        # 等待端口释放（最多 3 秒）
        for ($i = 0; $i -lt 15; $i++) {
            $remaining = foreach ($chkPort in $CheckPorts) {
                Get-NetTCPConnection -LocalPort $chkPort -State Listen -ErrorAction SilentlyContinue |
                    Where-Object { $TargetPidSet.Contains([int]$_.OwningProcess) }
            }
            if (!$remaining) { break }
            Start-Sleep -Milliseconds 200
        }
    } else {
        Write-Ok "未发现运行中的本地服务进程"
    }
}

# 2. 检查并停止 Docker Compose 容器
if ($Mode -in @('all', 'docker')) {
    $DockerPipe = Get-ChildItem '\\.\pipe\docker*' -ErrorAction SilentlyContinue
    $DockerCmd = Get-Command docker -ErrorAction SilentlyContinue

    if ($DockerPipe -and $DockerCmd) {
        Write-Step "检查 Docker Compose 容器状态"
        $runningIds = docker compose -f deploy/compose.yaml ps -q 2>$null
        if ($LASTEXITCODE -eq 0 -and $runningIds) {
            docker compose -f deploy/compose.yaml down
            if ($LASTEXITCODE -eq 0) {
                Write-Ok "已停止并移除本项目 Docker 容器"
                $StoppedAnything = $true
            }
        } else {
            Write-Ok "未发现运行中的本项目 Docker 容器"
        }
    } elseif ($Mode -eq 'docker') {
        Write-Ok "Docker Desktop 当前未运行，无需关闭容器"
    }
}

Write-Host ""
if ($StoppedAnything) {
    Write-Host "  系统已全部安全关闭，端口已释放。" -ForegroundColor Green
} else {
    Write-Host "  当前没有正在运行的系统服务，所有目标端口已处于空闲状态。" -ForegroundColor Green
}
exit 0
