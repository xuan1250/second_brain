[CmdletBinding()]
param(
    [switch]$SkipDocker,
    [switch]$SkipBackend,
    [switch]$DockerRuntime
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$RuntimeProject = "second-brain-validation-$([guid]::NewGuid().ToString('N').Substring(0, 8))"

function Invoke-NativeStep {
    param([string]$Name, [string]$Command, [string[]]$Arguments = @())
    Write-Host "==> $Name"
    & $Command @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) { throw "$Name failed with exit code $exitCode" }
}

function Invoke-Step {
    param([string]$Name, [scriptblock]$Action)
    Write-Host "==> $Name"
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE" }
}

Push-Location $Root
try {
    if (-not (Test-Path -LiteralPath "backend/.env" -PathType Leaf)) {
        throw "backend/.env is missing. Create it from backend/.env.example before Compose startup; its contents are never read by this validator."
    }
    if (-not (Test-Path -LiteralPath "backend/config.yaml" -PathType Leaf)) {
        throw "backend/config.yaml is missing or is not a regular file."
    }

    Push-Location license-server
    try {
        Invoke-NativeStep "License dependency install" "npm.cmd" @("ci", "--ignore-scripts")
        Invoke-NativeStep "License server tests" "npm.cmd" @("test")
        Invoke-NativeStep "License server typecheck" "npm.cmd" @("run", "typecheck")
    } finally { Pop-Location }
    Push-Location frontend
    try {
        Invoke-NativeStep "Frontend dependency install" "npm.cmd" @("ci", "--ignore-scripts")
        Invoke-NativeStep "Frontend API/SSE tests" "node" @("--test", "tests/api-error-and-sse.test.mts")
        Invoke-NativeStep "Frontend build" "npm.cmd" @("run", "build")
    } finally { Pop-Location }
    if (-not $SkipBackend) {
        Push-Location backend
        try {
            Invoke-NativeStep "Backend frozen sync" "uv" @("sync", "--frozen")
            $windowsPython = Join-Path (Get-Location) ".venv/Scripts/python.exe"
            if (Test-Path -LiteralPath $windowsPython -PathType Leaf) {
                Invoke-NativeStep "Backend compliance tests" $windowsPython @("-m", "pytest", "--noconftest", "tests/test_license_compliance_gate.py")
            } else {
                Invoke-NativeStep "Backend compliance tests" "uv" @("run", "pytest", "--noconftest", "tests/test_license_compliance_gate.py")
            }
        } finally { Pop-Location }
    }
    if (-not $SkipDocker) {
        Invoke-NativeStep "CPU Compose configuration" "docker" @("compose", "-f", "docker-compose.yml", "config", "--quiet", "--no-env-resolution")
        Invoke-NativeStep "GPU Compose configuration" "docker" @("compose", "-f", "docker-compose.yml", "-f", "docker-compose.gpu.yml", "config", "--quiet", "--no-env-resolution")
        Invoke-NativeStep "CPU image build" "docker" @("compose", "-f", "docker-compose.yml", "build", "second-brain")
        Invoke-NativeStep "GPU image build" "docker" @("compose", "-f", "docker-compose.yml", "-f", "docker-compose.gpu.yml", "build", "second-brain")

        if ($DockerRuntime) {
            $runtimeRoot = Join-Path ([System.IO.Path]::GetTempPath()) $RuntimeProject
            $runtimeData = Join-Path $runtimeRoot "data"
            New-Item -ItemType Directory -Path $runtimeData -Force | Out-Null
            $runtimeOverride = Join-Path $runtimeRoot "docker-compose.validation.yml"
            @"
services:
  second-brain:
    ports:
      - "127.0.0.1:18000:8000"
    volumes:
      - type: bind
        source: $runtimeData.Replace('\', '/')
        target: /app/data
  qdrant:
    ports:
      - "127.0.0.1:16333:6333"
"@ | Set-Content -LiteralPath $runtimeOverride -Encoding utf8
            $runtimeArgs = @("--project-name", $RuntimeProject, "-f", "docker-compose.yml", "-f", $runtimeOverride)
            $started = $false
            try {
                Invoke-NativeStep "CPU stack startup" "docker" ($runtimeArgs + @("up", "-d"))
                $started = $true
                $deadline = [DateTime]::UtcNow.AddSeconds(120)
                $ready = $false
                while ([DateTime]::UtcNow -lt $deadline) {
                    $statusJson = docker compose @($runtimeArgs + @("ps", "--all", "--format", "json")) 2>$null | ConvertFrom-Json
                    $servicesReady = @($statusJson).Count -ge 2 -and @($statusJson | Where-Object { $_.Service -eq "qdrant" -and $_.State -eq "running" -and $_.Health -eq "healthy" }).Count -eq 1 -and @($statusJson | Where-Object { $_.Service -eq "second-brain" -and $_.State -eq "running" -and $_.Health -eq "healthy" }).Count -eq 1
                    if ($servicesReady) {
                        try {
                            $health = (curl.exe --fail --silent --show-error --connect-timeout 2 --max-time 5 http://127.0.0.1:18000/api/v1/system/health | ConvertFrom-Json)
                            $readyz = curl.exe --fail --silent --show-error --connect-timeout 2 --max-time 5 http://127.0.0.1:16333/readyz
                            if ($health.status -eq "ok" -and $health.database -eq "ok" -and $health.qdrant -eq "ok" -and $readyz) { $ready = $true; break }
                        } catch { }
                    }
                    Start-Sleep -Seconds 2
                }
                if (-not $ready) {
                    docker compose @($runtimeArgs + @("ps", "--all"))
                    docker compose @($runtimeArgs + @("logs", "--no-color", "--tail", "200", "second-brain", "qdrant"))
                    throw "CPU stack did not become healthy before the 120-second deadline."
                }
                $stats = curl.exe --fail --silent --show-error --connect-timeout 2 --max-time 5 http://127.0.0.1:18000/api/v1/system/stats | ConvertFrom-Json
                if ($stats.embedding.resolved_device -ne "cpu" -or $stats.ingestion.resolved_device -ne "cpu") { throw "CPU stats did not report CPU resolution." }
                $identity = docker compose @($runtimeArgs + @("exec", "-T", "second-brain", "python", "-c", "import getpass, os, torch; assert getpass.getuser() == 'appuser'; assert os.getuid() == 10001; assert os.getgid() == 10001; assert not torch.cuda.is_available(); print('appuser 10001 cpu')"))
                if ($LASTEXITCODE -ne 0) { throw "CPU container identity/device assertion failed." }
            } finally {
                docker compose @($runtimeArgs + @("down", "--volumes", "--remove-orphans")) 2>$null
                Remove-Item -LiteralPath $runtimeRoot -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }
    Write-Host "Deployment validation passed. Structural Compose checks use --no-env-resolution; dotenv contents were not read or printed by this validator."
} finally {
    Pop-Location
}
