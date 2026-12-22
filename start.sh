#!/usr/bin/env bash
# KLH Academic Rules Assistant - One-Command Startup Script (Linux / macOS / WSL / Git Bash)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo ""
echo "=== KLH Academic Rules Assistant ==="

# 1. Check prerequisites
if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "[ERROR] Python 3 is not installed or not on PATH." >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "[ERROR] Node.js / npm is not installed or not on PATH." >&2
  exit 1
fi

# 2. Check .env
if [ ! -f "$ROOT/.env" ]; then
  if [ -f "$ROOT/.env.example" ]; then
    cp "$ROOT/.env.example" "$ROOT/.env"
    echo "[ACTION REQUIRED] Created .env from .env.example."
    echo "Add your OPENROUTER_API_KEY to .env and re-run ./start.sh"
    exit 1
  fi
  echo "[ERROR] Missing .env and .env.example" >&2
  exit 1
fi

# 3. Backend virtual environment + dependencies
VENV_DIR="$ROOT/.venv"
if [ ! -d "$VENV_DIR" ]; then
  echo "[1/4] Creating Python virtual environment (.venv)..."
  "$PY_BIN" -m venv "$VENV_DIR"
fi

if [ -f "$VENV_DIR/bin/python" ]; then
  VENV_PY="$VENV_DIR/bin/python"
else
  VENV_PY="$VENV_DIR/Scripts/python.exe"
fi

echo "[2/4] Ensuring backend dependencies are installed..."
"$VENV_PY" -m pip install --quiet -r "$ROOT/backend/requirements.txt"

# 4. Build hybrid index & page PNGs if missing
if [ ! -f "$ROOT/data/index/hybrid_index.pkl" ] || [ ! -f "$ROOT/frontend/public/pages/page_2.png" ]; then
  echo "[3/4] Building hybrid index & PDF page previews..."
  "$VENV_PY" -m backend.ingest
else
  echo "[3/4] Hybrid index already built (skipping ingest)."
fi

# 5. Install frontend dependencies if missing
if [ ! -d "$ROOT/frontend/node_modules" ]; then
  echo "[4/4] Installing frontend npm dependencies..."
  (cd "$ROOT/frontend" && npm install --no-audit --no-fund)
else
  echo "[4/4] Frontend node_modules present (skipping npm install)."
fi

# 6. Cleanup trap so Ctrl+C stops both backend & frontend cleanly
BACK_PID=""
FRONT_PID=""
cleanup() {
  echo ""
  echo "Stopping servers..."
  [ -n "$FRONT_PID" ] && kill "$FRONT_PID" 2>/dev/null || true
  [ -n "$BACK_PID" ] && kill "$BACK_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  echo "Stopped."
}
trap cleanup EXIT INT TERM

echo ""
echo "Starting Backend (http://127.0.0.1:8000)..."
"$VENV_PY" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload &
BACK_PID=$!

# Wait for backend health check
for _ in $(seq 1 30); do
  if "$VENV_PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)" >/dev/null 2>&1; then
    echo "Backend is live!"
    break
  fi
  sleep 0.5
done

echo "Starting Frontend (http://127.0.0.1:5173)..."
(cd "$ROOT/frontend" && npm run dev -- --host 127.0.0.1 --port 5173) &
FRONT_PID=$!

echo ""
echo "Portal:   http://127.0.0.1:5173"
echo "API Docs: http://127.0.0.1:8000/docs"
echo "Press Ctrl+C to stop both servers."
echo ""

wait "$BACK_PID" "$FRONT_PID"
