# AIHand v2 one-click local full-stack launcher (FastAPI + React Vite)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "Starting AIHand v2 Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$apiProc = Start-Process -FilePath "$root\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--app-dir", "apps/api", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -PassThru

Write-Host "Starting AIHand v2 Frontend (http://localhost:5173)..." -ForegroundColor Green
Push-Location "$root\apps\web"
try {
    npm run dev
}
finally {
    Pop-Location
    if ($apiProc -and !$apiProc.HasExited) {
        Stop-Process -Id $apiProc.Id -Force
    }
}
