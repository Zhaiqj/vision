# VISION 开发交接

本轮在 GLM-GO 分支迭代，基线 v0.2.0（19de8a7）。接手先核对远端状态，阅读[发布规范](docs/RELEASING.md)和[版本说明](docs/releases/v0.2.0.md)。

## 当前体验

- [启动步骤](README.md) · [模型来源](models/README.md) · [产品方向与版本](docs/ROADMAP.md)
- 界面为暗色工作台：左栏模型档案，中间可交互三维场景，底部 Token 流转轨道。默认 Qwen4-35B-A3B，13 个文本主干可切换。
- 三维场景改用标准材质、平行光与辉光后处理，层块有厚度与投影；每层左侧的类型条码标注注意力类型，专家阵列按配置绘制。
- 场景中有常驻数据流光点；播放教学时出现 Token 标记，随步骤移动到当前模块。
- 左栏新增规格标签、注意力类型分布条与 20 列层导航，可点击跳层。底部轨道显示 输入 → 嵌入 → 层 → 归一化 → 残差 → LM Head → 采样，教学步骤与轨道高亮同步。
- M2.1 教学仍为 Qwen3-8B 的 12 步，6.5 秒自动推进，手动跳步暂停。第 4 步可打开 GQA 分组，专家层可打开路由面板。
- M2.2 完成：Qwen4-35B-A3B 有独立 12 步教程，走完第一个「3 层 DeltaNet + 1 层 QSA」周期。教程按模型注册在 lesson.ts，步骤是具名对象，播放与回退逻辑共用。DeltaNet 层可展开状态更新面板，QSA 层可展开候选筛选面板。
- 数据与教学示例边界不变：分词、采样、路由分数和二维向量仅用于教学，未实现真实激活。Qwen4 四路混合、Kimi AttnRes、DeepSeek mHC 的连线仍为简化表示。

## 下一步

1. 为主包做代码分割，把 three 与后处理拆成独立 chunk。当前构建 782 kB，仍有体积提示。
2. 回归移动端：教学模式的底部面板、轨道与层导航在窄屏下的可读性。
3. 为 GLM、DeepSeek 等模型补充教程，复用现有注册表与机制面板。

## 本轮验证

Linux，Node 24 与 Python 3.12。仓库根目录运行以下命令。

~~~powershell
python scripts/check_repo.py
python -m pytest backend -q
cd frontend
node --experimental-strip-types --test lesson.test.mjs
npm run build
~~~

仓库检查通过（9 个 Markdown、13 个模型快照），后端 10 项与前端 2 项测试通过，生产构建成功。主包约 782 kB（gzip 216 kB），构建有体积提示。浏览器检查覆盖 Qwen4 总览与第 1 层、Qwen4 教程 12 步（第 3 → 4 → 5 层切换、重播无残留）、DeltaNet 状态面板、QSA 候选面板、Qwen3 教学与 GQA 面板、MoE 路由面板、GLM-5.4 三段循环、390 px 移动端布局。未验证实体手机、GPU 性能和全部模型连续播放。
