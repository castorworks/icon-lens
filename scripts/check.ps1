# Run from any directory. The browser checks use real local weights and Chrome.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$failures = @()
Push-Location $root
try {
    $envBackup = $env:PYTHONUTF8
    $env:PYTHONUTF8 = "1"
    $logDir = Join-Path $root ("logs/regression-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    $checks = [ordered]@{
        unit_and_integration = @("-m", "unittest", "-v")
        studio = @("-m", "tests.smoke.smoke_studio")
        lab = @("-m", "tests.smoke.smoke_lab")
        versions = @("-m", "tests.smoke.smoke_versions")
        ranking = @("-m", "tests.smoke.smoke_ranking")
        vision_jobs = @("-m", "tests.smoke.smoke_vision_jobs")
    }
    foreach ($name in $checks.Keys) {
        $arguments = $checks[$name]
        $log = Join-Path $logDir "$name.log"
        Write-Host "Running $name"
        & $python -u @arguments *> $log
        if ($LASTEXITCODE -ne 0) {
            $failures += $name
            Get-Content -LiteralPath $log -Tail 25
        } else {
            Write-Host "PASS $name"
        }
    }
    Write-Host "Logs saved to $logDir"
    if ($failures.Count) { throw "Failed checks: $($failures -join ', ')" }
} finally {
    $env:PYTHONUTF8 = $envBackup
    Pop-Location
}
