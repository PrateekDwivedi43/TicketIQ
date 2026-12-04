# Start TicketIQ on this machine. Activate the environment first:  conda activate ml
#
#   .\run.ps1            full app, tickets saved to data\ticketiq.db
#   .\run.ps1 -Demo      public demo mode: nothing stored
#   .\run.ps1 -Port 9000
param(
    [int]$Port = 8000,
    [switch]$Demo,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "artifacts\models\queue\latest.json")) {
    Write-Error "No trained models. Run the training commands in README.md first."
}

# Settings such as the database address live in .env, which Git ignores.
if (Test-Path ".env") {
    foreach ($line in Get-Content ".env") {
        if ($line -match '^\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$' -and -not (Test-Path "env:$($Matches[1])")) {
            Set-Item "env:$($Matches[1])" $Matches[2].Trim('"', "'")
        }
    }
}

$env:TICKETIQ_PUBLIC_DEMO = if ($Demo) { "1" } else { "0" }
if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = "2" }
if (-not $env:OPENBLAS_NUM_THREADS) { $env:OPENBLAS_NUM_THREADS = "2" }

Write-Host "TicketIQ: http://127.0.0.1:$Port  (Ctrl+C to stop)"
# Bound to this machine only: there is no login.
& $Python -m uvicorn ticketiq.api.app:create_app --factory --host 127.0.0.1 --port $Port
