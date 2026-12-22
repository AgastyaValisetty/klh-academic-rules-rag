# KLH Academic Rules Assistant - One-Click Startup Script (Windows PowerShell)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host ""
Write-Host "=== KLH Academic Rules Assistant ===" -ForegroundColor Cyan

# 1. Check prerequisites
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Python is not installed or not on PATH." -ForegroundColor Red
    exit 1
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Node.js / npm is not installed or not on PATH." -ForegroundColor Red
    exit 1
}

# 2. Check .env
if (-not (Test-Path "$Root\.env")) {
    if (Test-Path "$Root\.env.example") {
        Copy-Item "$Root\.env.example" "$Root\.env"
        Write-Host "[ACTION REQUIRED] Created .env from .env.example." -ForegroundColor Yellow
        Write-Host "Please add your OPENROUTER_API_KEY to .env and re-run start.ps1" -ForegroundColor Yellow
        exit 1
    }
    Write-Host "[ERROR] Missing .env and .env.example" -ForegroundColor Red
    exit 1
}

# 3. Backend virtual environment + dependencies
$VenvDir = "$Root\.venv"
$VenvPython = "$VenvDir\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/4] Creating Python virtual environment (.venv)..." -ForegroundColor Green
    python -m venv $VenvDir
}
Write-Host "[2/4] Ensuring backend dependencies are installed..." -ForegroundColor Green
& $VenvPython -m pip install --quiet -r "$Root\backend\requirements.txt"

# 4. Build hybrid index & page previews if missing
if (-not (Test-Path "$Root\data\index\hybrid_index.pkl") -or -not (Test-Path "$Root\frontend\public\pages\page_2.png")) {
    Write-Host "[3/4] Building hybrid index & PDF page previews..." -ForegroundColor Green
    & $VenvPython -m backend.ingest
} else {
    Write-Host "[3/4] Hybrid index already built (skipping ingest)." -ForegroundColor DarkGray
}

# 5. Install frontend dependencies if missing
if (-not (Test-Path "$Root\frontend\node_modules")) {
    Write-Host "[4/4] Installing frontend npm dependencies..." -ForegroundColor Green
    Push-Location "$Root\frontend"
    npm install --no-audit --no-fund
    Pop-Location
} else {
    Write-Host "[4/4] Frontend node_modules present (skipping npm install)." -ForegroundColor DarkGray
}

# 6. Start backend & frontend in separate named windows so logs stay clean and easy to close
Write-Host ""
Write-Host "Starting Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root'; `$host.UI.RawUI.WindowTitle = 'KLH RAG - Backend (:8000)'; & '$VenvPython' -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

# Wait briefly for backend health endpoint
Write-Host "Waiting for backend health check..." -ForegroundColor DarkGray
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2
        if ($resp.status -eq "ok") { $ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 500
}
if ($ready) {
    Write-Host "Backend is live!" -ForegroundColor Green
} else {
    Write-Host "[WARN] Backend health check timed out; frontend will still launch." -ForegroundColor Yellow
}

Write-Host "Starting Frontend (http://127.0.0.1:5173)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\frontend'; `$host.UI.RawUI.WindowTitle = 'KLH RAG - Frontend (:5173)'; npm run dev -- --host 127.0.0.1 --port 5173"

Start-Sleep -Seconds 2
Start-Process "http://127.0.0.1:5173"

Write-Host ""
Write-Host "Portal:   http://127.0.0.1:5173" -ForegroundColor Green
Write-Host "API Docs: http://127.0.0.1:8000/docs" -ForegroundColor Green
Write-Host "Close the two launched PowerShell windows to stop both servers." -ForegroundColor DarkGray
Write-Host ""
