# VISION · 三维大模型架构图解

**跟着一个 Token，看懂一层 Transformer，再看完整个模型。**

VISION 是一个以中文讲解为主的个人学习项目。浏览器里的实时 3D 场景展示经典 Transformer 和国内开放权重模型。交互灵感来自 [LLM Visualization](https://bbycroft.net/llm)，场景、代码与讲解独立实现。

> 本地预览覆盖 13 个文本主干。按播放跟随金色 Token，拖动进度条查看分流与汇合。先看 Qwen4 的四层周期，再切换到 GLM-5.4 的回路和 DeepSeek-V4.1-Flash 的双塔。点击模块展开代表层，或从层分布选择任一物理层。Qwen3-8B 的 12 步教学可在第 4 步点开 GQA 分组。参阅[后续方向与版本恢复](docs/ROADMAP.md)。

在 Qwen4 总览点击「记忆更新」或「稀疏检索」，也可以直接预览[第 1 层 DeltaNet](http://127.0.0.1:5173/?attention=delta) 和[第 4 层 QSA](http://127.0.0.1:5173/?attention=qsa)。先按下方播放键，再切换词和门值。每步使用缩小的教学数据。旧版后端需重启以载入新配置。

想验算单个数值，可以打开 [DeltaNet 单格写入](http://127.0.0.1:5173/?attention=delta&trace=write) 或 [QSA 加权读取](http://127.0.0.1:5173/?attention=qsa&trace=output)。点选矩阵格或输出分量，再播放，沿三维连线看两个因子相乘、乘积累加和最终写回。启用系统减少动态效果时，需手动点播放。

## 本地启动

使用 Python 3.10+ 和 Node.js 22.12+，在仓库根目录开两个终端。以下命令适用于 Windows PowerShell。

终端一启动只读模型服务。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

在 backend 目录内也可运行 `..\.venv\Scripts\python.exe -m uvicorn main:app`。两种方式任选其一。macOS 和 Linux 将虚拟环境解释器路径换成 `.venv/bin/python`。

终端二启动浏览器页面。

```shell
cd frontend
npm ci
npm run dev
```

打开 http://localhost:5173/ 或终端显示的地址。首次默认进入 Qwen4-35B-A3B。两端均用 Ctrl+C 停止。

在 http://127.0.0.1:8000/docs 可试用接口。GET /api/health 返回 `{"status":"ok"}`。GET /api/models 按模型 ID 排序。GET /api/models/qwen3-8b 返回[完整配置](models/qwen3-8b/model.json)。修改配置后重启后端。

根目录运行 `.\.venv\Scripts\python.exe -m pytest backend -q`，在 frontend 目录执行 `npm run build` 验证类型和生产构建。

## 三个入门任务

1. 在 GPT-3 175B 中定位第 96 层，观察多头注意力与两条残差路径。
2. 切到 Llama 3 8B，观察 32 个查询头与 8 组键值的关系。再看 Qwen3-8B 的层数和前馈中间维度有什么不同。
3. 在 GLM-5.1 依次展开第 3、4 层，查看稠密前馈网络如何换成专家阵列。更多模型细节见[目录](models/README.md)。

## 后续体验目标

从默认模型进入 Qwen3-8B 教学。拖动镜头查看 36 层结构，选中其中一层展开注意力和前馈网络。左栏点击「分组查询注意力」，镜头靠近 32 个查询头。选中一组，观察其中 4 个查询头如何共享一组键和值。

播放教学示例时，跟踪一个位置的隐藏状态从嵌入层经过各层，直到输出下一 Token 的候选分布。暂停、回退或切换章节时，讲解、镜头与高亮保持一致。模型维度来自公开配置，缩小的矩阵、示意数值和模拟路由有明确标记。

## 开发顺序

| 里程碑 | 可验收的结果 |
| --- | --- |
| M1 | 本地前后端跑通，浏览、选择和展开 Qwen3-8B 的三维结构 |
| M2 | 同一场景中播放 Token 教程，支持暂停、回退和自由探索 |
| M3 | 接入 DeepSeek-V3，验证 MLA、稠密层与专家层的差异 |
| M4 | 完成 Windows 本地启动、Docker Compose 部署和使用文档 |

后续优先补齐更多国内模型。双模型对比、自定义搭建与经典模型作为候选扩展。首版无需下载模型权重，也无需提供付费推理 API 密钥。

## 从这里接手

- [当前进度与下一项任务](PROGRESS.md) · 每次交接更新
- [开发代理指南](AGENTS.md) · 给不同模型和编码工具的共同约定
- [产品与技术决策](docs/DESIGN.md) · 交互、接口、验收和范围
- [模型目录](models/README.md) · 选型依据、公开来源与接入规则
- [贡献与交接](CONTRIBUTING.md) · 验证方式与可直接复用的任务提示词

在仓库根目录使用 Python 3.10+ 运行离线检查，无需安装第三方包。

```shell
python scripts/check_repo.py
```

检查范围包括文档相对链接、模型标识和首个模型的关键维度。不会启动应用或验证图形性能。

## 许可

本仓库采用 [Apache License 2.0](LICENSE)。模型权重不随仓库分发。

[版本发布规范](docs/RELEASING.md) · [v0.2.0 版本说明](docs/releases/v0.2.0.md)
