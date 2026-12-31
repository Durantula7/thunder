FROM node:22-slim AS board
WORKDIR /app/dashboard
COPY dashboard/package*.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
COPY results/metrics.json /app/results/metrics.json
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TMPDIR=/app/results/runtime HOME=/app/results/runtime \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY deploy/requirements-py311.txt /app/deploy/
RUN pip install --disable-pip-version-check --no-cache-dir -r deploy/requirements-py311.txt
COPY --from=board /app/dashboard/assets/ ./dashboard/assets/
COPY dashboard/index.html ./dashboard/
COPY src/ ./src/
COPY server/ ./server/
COPY scripts/ ./scripts/
COPY realtime/ ./realtime/
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,json,sys;sys.exit(json.load(urllib.request.urlopen('http://localhost:8000/api/health',timeout=4))['status']=='unavailable')"
CMD ["python", "-m", "uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
