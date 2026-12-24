# DIMEN3D launcher — opens Backend (port 8001) and Frontend (port 5173) in separate PowerShell windows

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"

Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$backendDir'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001"
)

Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$frontendDir'; npm run dev"
)

Write-Host "DIMEN3D started:" -ForegroundColor Cyan
Write-Host "  Backend API : http://127.0.0.1:8001/docs" -ForegroundColor Gray
Write-Host "  Frontend UI : http://localhost:5173" -ForegroundColor Gray
