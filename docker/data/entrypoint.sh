#!/bin/sh
set -eu

cd /app

# 允许通过 docker compose run --rm setup python -m pytest ... / sh 执行测试或诊断命令
if [ "$#" -gt 0 ]; then
  exec "$@"
fi

RAW_DIR="${THUNDER_RAW_DATA_DIR:-/raw}"
RELEASE="${B_RELEASE_VERSION:-202606-v1}"
TRAIN_FLAG="${TRAIN_IN_SETUP:-0}"
TRAIN_STEPS="${B_TRAIN_STEPS:-956}"
THREADS="${TORCH_NUM_THREADS:-8}"
DEVICE="${TRAIN_DEVICE:-auto}"

echo "[setup] raw dir: ${RAW_DIR}"
for f in lightning_points_202606.csv weather_1h_2km.csv grid_2km.csv faults.csv lines.csv towers.csv measures_library.csv regulations_index.csv; do
  if [ ! -f "${RAW_DIR}/${f}" ]; then
    echo "[setup] ERROR: missing raw CSV: ${RAW_DIR}/${f}" >&2
    echo "[setup] pass --data-dir <path-to-02-raw-data> to setup.bat" >&2
    exit 2
  fi
done

echo "[setup] 1/4 validate 8 CSVs (M1) ..."
python scripts/01_data_check.py

echo "[setup] 2/4 build Parquet + DuckDB warehouse (M2) ..."
python scripts/etl_parquet_duckdb.py --force --publish-version "${RELEASE}"

if [ "${TRAIN_FLAG}" = "1" ]; then
  echo "[setup] 3/4 train full B pipeline in container (CPU, may take 15-25 min) ..."
  rm -rf "/app/artifacts/${RELEASE}"
  python scripts/00_compute_smoke.py --device "${DEVICE}" --batch-size 1 --threads "${THREADS}"
  python scripts/02_train_model.py --steps "${TRAIN_STEPS}" --batch-size 2 --lr 1e-3 --seeds 42 --device "${DEVICE}" --threads "${THREADS}" --force
  python scripts/03_train_experiment.py --steps "${TRAIN_STEPS}" --batch-size 2 --lr 1e-3 --seeds 42 2026 --device "${DEVICE}" --threads "${THREADS}" --force
  python scripts/b_publish_and_report.py --version "${RELEASE}"
else
  echo "[setup] 3/4 import prebuilt model artifacts if available ..."
  if [ -f "/seed-artifacts/${RELEASE}/manifest.json" ]; then
    echo "[setup] found seed artifacts /seed-artifacts/${RELEASE}; importing into artifacts volume ..."
    rm -rf "/app/artifacts/${RELEASE}"
    cp -a "/seed-artifacts/${RELEASE}" "/app/artifacts/${RELEASE}"
    cp -a "/seed-artifacts/${RELEASE}/.etl_complete.json" "/app/artifacts/${RELEASE}/" 2>/dev/null || true
  elif [ -f "/app/artifacts/${RELEASE}/manifest.json" ]; then
    echo "[setup] artifacts volume already has release ${RELEASE}; keeping it."
  else
    echo "[setup] WARNING: no prebuilt ${RELEASE} artifacts found (artifacts are gitignored)."
    echo "[setup] Only data warehouse + v0-data were imported. To train and publish in Docker run:"
    echo "[setup]     setup.bat --train --data-dir <raw-data-dir>"
    echo "[setup] Or copy a teammate's artifacts/${RELEASE}/ into the local artifacts/ dir and rerun setup.bat."
  fi
fi

if [ -f "/app/artifacts/${RELEASE}/manifest.json" ]; then
  # 默认 setup 的 results 在命名卷里；从 repo 只读 seed 复制官方 run 摘要，便于刷新指标/质量报告
  if [ ! -f "/app/results/official_runs.json" ] && [ -f "/app/seed-results/official_runs.json" ]; then
    mkdir -p /app/results/runs
    cp /app/seed-results/official_runs.json /app/results/official_runs.json || true
    cp /app/seed-results/runs/*.json /app/results/runs/ 2>/dev/null || true
  fi
  echo "[setup] refresh reports/quality for release ${RELEASE} ..."
  python scripts/b_publish_and_report.py --skip-publish --version "${RELEASE}" || true
fi

echo "[setup] 4/4 verify persisted Docker volumes ..."
python /usr/local/bin/verify_setup.py
echo "[setup] DONE release=${RELEASE}"
