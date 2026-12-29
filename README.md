# 某地区 10 kV 配电网雷电风险预测与雷电智能体综合项目

> 对外统一表述：**某地区电网 10 kV 线路脱敏样本（2026）**。严禁上传原始 CSV 数据包至公网平台或叠加真实地图底图。

本仓库提供三人小组（**A：M1+M4**、**B：M2+M5**、**C：M3+M6 + 公共底座**）黑盒解耦协作所需的**工程框架、公共硬口径底座与插件式 FastAPI 对接路由**。各模块内部的技术选型与实现思路均由负责人自主设计，底座仅约定对外契约。

## 1 分钟本地启动底座（Mock 联调模式）

```powershell
# 1. 创建并激活 Python 3.12 虚拟环境（首次）
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装极简底座与测试依赖
pip install -e ".[dev]"

# 3. 拷贝环境变量模板（按需填写本机 CSV 路径，勿提交 .env）
Copy-Item .env.example .env

# 4. 运行契约与路由自动化自检
pytest -v

# 5. 启动对接网关（含默认内存 Mock 占位实现）
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

启动后访问：
- 联调检测占位页：`http://127.0.0.1:8000/`
- 交互式 API 文档（Swagger UI）：`http://127.0.0.1:8000/docs`

## 团队必读文档

- [团队协作开发手册](docs/COLLABORATION_GUIDE.md) — 分工边界、硬口径速查、目录所有权、模块接入方式与 Git 规范
- [跨模块数据与路由契约手册](docs/contracts/API_AND_DATA_CONTRACTS.md) — `data/` 最小文件契约、HTTP/SSE JSON 契约与 M6 工具返回契约
