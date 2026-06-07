@echo off
setlocal EnableExtensions

cd /d "%~dp0"
title GROVEE LIGHT - local dev

echo.
echo  GROVEE LIGHT - Gemma 3 1B (text)
echo  =================================
echo  Dev server ONLY - do NOT open docs\ folder directly.
echo.

where node >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Node.js is not installed.
  echo         Download LTS: https://nodejs.org/
  pause
  exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
  echo [ERROR] npm not found in PATH.
  pause
  exit /b 1
)

echo Node:
node -v
echo npm:
call npm -v
echo.

call node scripts\check-node.mjs
if errorlevel 1 (
  echo.
  echo Tip: if you use nvm-windows, run:  nvm install 22   then   nvm use 22
  pause
  exit /b 1
)

set "npm_config_engine_strict=false"

if exist "node_modules\vite\package.json" (
  findstr /C:"\"version\": \"8." node_modules\vite\package.json >nul 2>&1
  if not errorlevel 1 (
    echo Old Vite 8 detected — reinstalling dependencies...
    rmdir /s /q node_modules 2>nul
  )
)

if not exist "node_modules\nul" (
  echo Installing dependencies ^(first time only^)...
  call npm install --no-fund
  if errorlevel 1 (
    echo [ERROR] npm install failed.
    pause
    exit /b 1
  )
)

set "PORT=5173"
set "URL=http://127.0.0.1:%PORT%/"

echo.
echo Starting GROVEE LIGHT at %URL%
echo Model: google/gemma-3-1b-it ^(~0.9GB download^)
echo Press Ctrl+C to stop. Restart after code changes ^(especially worker^).
echo.

call npm run dev -- --host 127.0.0.1 --port %PORT% --open

if errorlevel 1 (
  echo [ERROR] Dev server failed.
  pause
  exit /b 1
)

pause
