# VISION 开发交接

当前分支 GPT-GO，基线 19de8a7（v0.2.0）。本轮仅作本地开发，GLM-GO 是独立分支。发布前先读[版本规范](docs/RELEASING.md)，另见[上次版本说明](docs/releases/v0.2.0.md)。

## 当前体验

- [启动步骤](README.md) · [模型来源](models/README.md) · [产品方向](docs/ROADMAP.md) · [交互与实现](docs/DESIGN.md)
- 默认 Qwen4-35B-A3B。13 个文本主干都能在总览与单层中播放。金色标记跟随选定位置，粉色为旁路，专家分流用淡紫色。手动旋转、跳步或拖进度条会暂停。系统减少动态效果开启时按播放启动。
- 总览按代表层折叠。对照 Qwen4 首周期、GLM-5.4 的第 27–54 层回路、DeepSeek-V4.1-Flash 的双塔和全局 KV、Kimi-K3 的递推记忆与潜在注意力。点击区间进入首层，层分布保留所有物理层。Qwen3-8B 导览 12 步，每步 5.5 秒。第 4 步可点 GQA 查看分组。专家路由示意与三维图使用同一位置。
- frontend/src/main.tsx 协调选择和播放时钟，architecture.ts 管分段与时间定位，graph.ts 生成三维数据与主路径、分支，scene.ts 渲染及拾取。模型事实以 models/ 的快照为准。添加新机制先看 model.ts 的 describe 和后端配置校验，再做几何和测试。
- 没有接入权重。分词、路由、采样与向量皆为教学示意。总览专家分组，单层按配置绘制路由专家。混合残差、AttnRes、全局 KV 都做了简化。没有单独展开 DeepSeek mHC 混合矩阵、跨层索引共享或视觉编码器。相近架构共享布局。

## 下一步

1. Qwen4 首层的 DeltaNet 状态更新和第 4 层的 QSA 候选筛选可继续做成可点击的局部演示。先固定上游源码版本，逐项记录参数来源。验收第 3 → 4 → 5 层切换时，几何、说明与类型同步。
2. 将 lesson.ts 元组拆为具名对象，按模型注册教程，补充来源。保留现有 Qwen3 第 4 步、KV 8、两次残差和切换模型回归检查。
3. 测实体手机的帧率和频繁切换 Token 时的 WebGL 资源占用。当前切换示例位置会重建三维场景和视角，可优化为原位更新路由。

## 本轮验证

Windows。在仓库根目录执行以下命令。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 scripts/check_repo.py
.\.venv\Scripts\python.exe -X utf8 -m pytest backend -q
Set-Location frontend
node --experimental-strip-types --test graph.test.mjs lesson.test.mjs
npm.cmd run build
~~~

前端 19 项、后端 10 项和生产构建通过。graph.test.mjs 检查所有模型总览和每层的主路径连续性、几何有效性、循环、KV、专家分流与残差时序。浏览器桌面检查 Qwen4、DeepSeek-V4.1-Flash、GLM-5.4、Qwen3-8B 教学暂停、跳到第 4 步及进度归零。390 × 844 视口检查 Qwen4 总览、选层和路由弹窗。未在实体手机测帧率，未逐个看完 13 个模型的完整播放。主包约 786 kB，Vite 提示包体较大。Starlette 测试客户端有弃用提示。
