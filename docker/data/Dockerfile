FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# B 流水线依赖：PyTorch 安装 CPU-only 轮子，避免把 CUDA 运行时打进镜像
COPY pipeline/requirements-b.txt /tmp/requirements-b.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && pip install --no-cache-dir -r /tmp/requirements-b.txt \
    && pip install --no-cache-dir "pytest>=8.0"

COPY docker/data/entrypoint.sh /usr/local/bin/data-entrypoint
COPY docker/data/verify_setup.py /usr/local/bin/verify_setup.py
RUN chmod +x /usr/local/bin/data-entrypoint

ENTRYPOINT ["/usr/local/bin/data-entrypoint"]
