$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
Write-Host "Starting FloodVision..." -ForegroundColor Cyan
& "$PSScriptRoot\venv\Scripts\python.exe" -m streamlit run "$PSScriptRoot\app.py"
