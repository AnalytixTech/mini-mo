# Starts the mini mo server. Usage:  ./run.ps1
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "venv not found. Run: python -m venv .venv" }
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
