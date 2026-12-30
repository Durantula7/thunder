#!/bin/sh
set -eu

cd /app

# 自动选择 ASGI 入口：优先 C 按 PDF 实现的 server.main:app，其次旧底座 backend.app:app
if [ -n "${APP_MODULE:-}" ]; then
  MODULE="${APP_MODULE}"
elif [ -f /app/server/main.py ]; then
  MODULE="server.main:app"
else
  MODULE="backend.app:app"
fi

echo "[backend] ASGI module: ${MODULE}"
echo "[backend] LIGHTNING_RELEASE=${LIGHTNING_RELEASE:-unset} THUNDER_PROVIDER_MODE=${THUNDER_PROVIDER_MODE:-mock}"

exec python -m uvicorn "${MODULE}" \
  --host 0.0.0.0 \
  --port "${THUNDER_PORT:-8000}" \
  --proxy-headers
