# VISION 开发交接

本轮版本 v0.2.0，开发分支 feature/token-tour，基线 d10ca03。接手先核对远端状态，阅读[发布规范](docs/RELEASING.md)和[版本说明](docs/releases/v0.2.0.md)。

## 当前体验

- [启动步骤](README.md) · [模型来源](models/README.md) · [产品方向与版本](docs/ROADMAP.md)
- 默认 Qwen4-35B-A3B。13 个文本主干可切换。按层选择，绿色箭头为主路径，紫色为旁路。四段默认只为排版，GLM 按循环区分段，DeepSeek-V4.1 标出编码与解码边界。
- M2.1 完成。进入 Qwen3-8B 教学，12 步按 6.5 秒自动推进。手动跳步会暂停。第 4 步点 GQA 或左侧按钮，选 KV 8 查看 Q29–Q32。切到专家层点紫色阵列查看路由。
- frontend/src/main.tsx 管选择、定时器与模型重置，lesson.ts 存放示意步骤与小矩阵计算。scene.ts 按层重建 Three.js，focus 按目标标识变色和移动镜头。Heads.tsx 和 Experts.tsx 是二维交互。model.ts 的 describe 读配置，backend/main.py 的 Scheduled 校验归一化层表。
- 数据来自仓库快照。没有调用推理服务。分词、采样、路由分数和二维向量仅用于教学。Qwen4 四路混合、Kimi AttnRes、DeepSeek mHC 的连线为简化表示。DeepSeek-V4.1 省略全局 KV 复用路径。MiniMax 仅展示配置标志。未实现真实激活和视觉编码器。

## 下一步 · M2.2 优先做 Qwen4 首个四层周期

1. 在 Qwen4 首层点 DeltaNet 展开状态更新，切到第 4 层点 QSA 查看候选位置筛选。将层内差异画在场景上，逐层保留来源。先核对上游源码及固定 revision。
2. 把 lesson.ts 元组拆成具名对象，显式提供 layer、target、说明和来源。去掉 main.tsx 的步骤序号区间判断。按模型注册教程，复用暂停与回退。
3. 验收第 3 → 4 → 5 层切换时类型、颜色与说明一致。播放中拖拽暂停，重播无残留。保留 Qwen3 第 4 步、KV 8、两次残差和切模型回归测试。

## 本轮验证

Windows，Node 24 与 Python 3.14。仓库根目录运行以下命令。

~~~powershell
.\.venv\Scripts\python.exe scripts/check_repo.py
.\.venv\Scripts\python.exe -m pytest backend -q
Set-Location frontend
node --experimental-strip-types --test lesson.test.mjs
npm.cmd run build
~~~

后端 10 项和前端 2 项通过。浏览器检查六个新模型切换、Qwen4 第 4 层、Qwen3 第 8 组、教学暂停与下一步、切模型清空、专家选择随位置变化。观察过窄屏布局，未测实体手机、全部步骤连续播放和 GPU 性能。主包约 749 kB，构建有体积提示。Starlette 测试客户端有弃用提示。
