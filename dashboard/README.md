# 配电网雷电监测与研判系统

A 负责三屏与问答界面。界面按 1920 × 1080 等比缩放，基于 Vue 3、TypeScript、Canvas、ECharts。运行依赖打包到本地。当前默认显示演示日的强雷暴时段，使用虚拟时间。

## 大屏交互

- 统一入口为 http://127.0.0.1:8070/ 。地图顶栏的“2D 热力 / 3D 柱图 / 3D 地形”切换同一图中的投影，不打开新页，不重取数据。时刻、图层、产品头、线路和选中格点保持一致。二维和三维相机分别记忆缩放和平移，柱图与地形共用三维视角，展开大图同样能切换。旧 view 参数作为一次性的初始视角兼容，服务页载入后移除该参数。
- 默认打开 3D 地形。三种视图共用浅青网格、颜色标尺和峰值卡。3D 地形和柱图共用相机，平滑密度在相邻格顶之间连续过渡，单格次数保留台阶。2D 热力和 3D 地形可在左下角选择“平滑密度”查看相对密度，选择“单格次数”核对各格原始计数。预测有结果时直接画发布概率。悬停格顶或侧面可读值，点击局部高点标签可定位。右侧“波浪起伏”可调节波幅或关闭动画。波浪只影响平滑密度的展示，颜色和数值取自静态密度。关掉波浪或把幅度调至 0 可读静态地形。单格次数和预测概率始终使用静态高度。
- 点击左侧“全部线路”查看十条线路及排序依据，选择某一行可在地图中高亮。历史查询时同一入口显示排名靠前的热点格点。
- 3D 柱图下可开关“格柱漂浮”。浮动沿 Z 轴移动整个格柱，柱长保持不变。左下角也能切换漂浮或静止。点击地图顶栏“闪电”独立开关事件动效。系统减少动态效果时停用浮动及闪电动画。
- 金色峰值标记按原始数据计算。实况按当前窗口与筛选后的落雷次数，预测按发布的未平滑概率。峰值卡显示格号、格心公里坐标、数值、并列数，点击定位。无正值时不选择虚构的最高点。
- 西南边界为原点，X 向东 0 至 142 km，Y 向北 0 至 130 km。格心 X=2×col+1、Y=2×row+1。柱图 Z 实况刻度按平方根缩放，预测概率按线性刻度显示。二维图北向上，指北针可将三维视角归北。
- 拖动旋转、滚轮缩放，Shift 加拖动平移，双击复位。点顶部指标查看详情，方向键、手势或按钮可切换指标。点击明细定位，按 Esc 退出详情或大图。

## 从项目根目录运行

使用 Node 22、npm 和带有 FastAPI、uvicorn 的 Python 3.10+。课程数据目录默认为项目根的 02_原始数据，可通过 THUNDER_RAW_DATA_DIR 覆盖。

```powershell
npm --prefix dashboard ci
npm --prefix dashboard run build
python -X utf8 dashboard/build_dashboard_data.py
python -X utf8 dashboard/serve.py
```

- 打开 http://127.0.0.1:8070/ 可选择 6 月日期。顶部切换实时监测、历史分析、风险预测。点击播放开始回放，悬停时间轴查帧，点击右侧明细定位落雷。全屏地图按 Esc 退出。
- 直接打开 dashboard/index.html 使用离线快照。只含导出日期。浏览器本地播放，无后端时不能调用智能体。切换快照日期用 `python dashboard/build_dashboard_data.py --date 2026-06-15`。
- 自动回放入口为 http://127.0.0.1:8070/?live=1&start=50&speed=1&loop=0 。A 的 serve.py 只读 CSV 并挂载 SSE 路由，/preview/day 是本地开发接口，不必在正式服务中实现。
- 开发中另开终端执行 `npm --prefix dashboard run dev`。每次构建会根据脚本和样式生成 `assets/version.json`，部署时请复制整个 assets 目录。在线页面切回前台时和每隔 30 秒检查版本，点击顶部的更新提示即可载入新界面。直接打开本地 HTML 时，重新加载即可。
- 运行时如 B 的文件尚未接入，地图明确采用观测密度。预测页的测试集评估读取 results/metrics.json 的 test 记录，只供模型比较。正式动态校验和风险排行只读 C 提供的结果。

## C 集成与研判

在项目根目录按正式服务的环境说明配置数据与依赖，构建后运行 `python -m uvicorn server.main:app --host 127.0.0.1 --port 8000 --workers 1`。打开 http://127.0.0.1:8000/ 即可同源访问研判、报告和回放。上文 8070 端口只用于 A 侧原始数据预览。正式服务只提供入口页和 assets 目录。

- 每个标签页使用会话号，同一标签页刷新后可以打开本会话的历史问答、历史报告。切换到新会话后旧请求不会插入新对话。会话号用于教学隔离。
- 勾选“带入页面条件”才随问题发送当前显示的条件。历史屏最多带入线路，起止时刻、极性、电流条件请在问题中说明。打开研判不会暂停回放。发送后即使画面推进，回答仍采用发送时的条件。
- 页面没有变化且已停止播放时，完整的预测回答可以自动定位。回放中或画面已变化时可点“定位到本次回答”。“生成当前报告”读取当前页面，“按本次回答生成全域报告”读取那条回答的时段。两者都按全域计算，可选重点线路条数。
- 断网后使用“按原请求重试”，保持原请求号和版本。数据切版会停止回放并刷新目录，需先核对时段再提交。历史报告按生成时的原版查看和下载。展开“查看报告证据与轨迹”可核对查询、结果、来源及有对应索引的规程。

C 的 FastAPI 通过 `from realtime.replay_gateway import router` 导入，执行 `app.include_router(router)`，不再添加前缀。设置 `app.state.release_version` 为 /api/meta 同版值。在挂载 dashboard 静态目录前注册业务 API。构建产物和 local/ 离线数据都不进 Git，演示机需用 npm ci 和 build 生成 assets，或单独带上已构建目录。正式部署避免对外暴露 local 下的快照。

1. /api/meta 必须含 shape、version、products、lines、planner、replay_available。支持的附加操作在 features 中声明。旧版模拟后端不兼容，页面在有本机快照时切换到离线模式。
2. 按 /api/observations/events 分页读取选定日期，按原始事件时间和行号排序。一天只读一次，以保留趋势图和历史筛选。/api/frame 取指定产品、起报时刻、预报头的未平滑概率和线路。线路详情、格点、试算各走独立接口。字段见 src/api.d.ts。
3. 问答使用 /api/chat，报告使用 POST /api/reports 和 GET /api/reports/{id}，工具轨迹使用 /api/traces/{trace_id}。确认带入条件才发送 context。报告展示为文本，下载为 Markdown。
4. 正式快照从本机同版接口导出。执行 `python dashboard/build_dashboard_data.py --api http://127.0.0.1:8000 --date 2026-06-15`。所选日期有预测时按清单包含全部已发布的头，建议先确认演示机可用内存。未发布的头不造值。

## 测试

安装 Python Playwright 及 Chromium、httpx，构建后从项目根目录执行以下命令。

```powershell
python -m unittest -v realtime.test_replay dashboard.tests.test_dashboard
python realtime/microbatch.py
```

浏览器测试使用 2026-06-15 的实况快照。隔离接口测试拦截测试浏览器的请求验证预测、问答和报告交互，不进入演示页面。日快照、截图与原始数据不得上传公共仓库。

### 真实服务端到端验证

以下命令在项目根目录执行，依赖上述前端构建结果、C 侧服务环境、pytest 和 Playwright。测试独立启动本机 Uvicorn，使用临时目录、隔离会话库和规则规划器。浏览器连接真实服务，不拦截 API。默认用明确标识的合成发布包验证预测工作流和换版。另行提供课程目录后再跑真实 CSV 对账和整日加载计时。

```powershell
python -m playwright install chromium --only-shell
$env:THUNDER_E2E_CSV = $env:THUNDER_RAW_DATA_DIR
python -m pytest -q dashboard/tests/test_server_e2e.py
python -m dashboard.tests.measure_service
```

计时脚本要求 `THUNDER_E2E_CSV` 指向八个课程文件所在的目录。每轮重启服务和浏览器，在服务就绪后测默认 6 月 15 日首屏，然后测首次切到 6 月 8 日全天、返回 15 日后再切回 8 日。核对 205 页和 102,347 条记录。保留系统文件缓存。连续三轮，每轮还做 10 次浏览器离线和恢复，测量恢复联网至下一连续帧显示的时间。脚本向标准输出写入 JSON，不写入正式评测成果。
