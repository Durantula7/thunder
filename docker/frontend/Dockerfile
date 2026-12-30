# 前端构建 + 运行镜像（为 A 的 Vue 3 + TypeScript + 本地 ECharts 应用预留）
#
# 两种模式自动适配：
#   1) dashboard/ 下没有 package.json：直接作为静态站点（当前占位页/纯静态构建产物）复制到 nginx；
#   2) dashboard/ 下有 package.json：在 Node 22 构建阶段执行 npm ci/install + npm run build，
#      自动采用 dist/index.html 或 build/index.html 作为发布产物（Vite 默认 dist）。
# 构建完成后由 nginx 提供静态页，并把 /api 反代到 backend:8000。

FROM node:22-alpine AS builder

WORKDIR /src
COPY dashboard/ /src/

RUN if [ -f package.json ]; then \
      if [ -f package-lock.json ]; then npm ci; else npm install; fi; \
      npm run build; \
      mkdir -p /out; \
      if [ -f dist/index.html ]; then \
        cp -a dist/. /out/; \
      elif [ -f build/index.html ]; then \
        cp -a build/. /out/; \
      else \
        echo "ERROR: dashboard/package.json exists but neither dist/index.html nor build/index.html was produced by npm run build." >&2; \
        echo "       Configure A's build output to dist/ (Vite default) or build/." >&2; \
        exit 1; \
      fi; \
    else \
      mkdir -p /out; \
      cp -a /src/. /out/; \
    fi

FROM nginx:1.27-alpine

COPY docker/frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /out/ /usr/share/nginx/html/

EXPOSE 80
