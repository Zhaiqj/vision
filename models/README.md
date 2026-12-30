# 模型目录

这里记录可复核的架构事实。配置入库、三维场景完成和教程完成是三个不同状态。

| 优先级 | 模型 | 用途 | 状态 |
| --- | --- | --- | --- |
| 1 | [Qwen3-8B](qwen3-8b/model.json) | 稠密模型与分组查询注意力 | 3D 原型 |
| 1 | [GPT-3 175B](gpt3-175b/model.json) | 96 层多头注意力，依据原论文表 2.1 | 3D 原型 |
| 1 | [Llama 3 8B](llama3-8b/model.json) | 稠密网络与 GQA，采用 NousResearch 配置镜像 | 3D 原型 |
| 1 | [Qwen3.6-27B](qwen36-27b/model.json) | 线性与完整注意力，观察第 3、4 层 | 文本主干 |
| 1 | [DeepSeek-V4-Flash](deepseek-v4-flash/model.json) | 查看前四层的窗口与压缩比变化 | 文本主干 |
| 1 | [GLM-5.1](glm-51/model.json) | 第 4 层开始使用专家网络 | 文本主干 |
| 1 | [Kimi K2.6](kimi-k26/model.json) | 第 2 层起展示 384 个路由专家 | 文本主干 |
| 2 | [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json) | 验证 MLA、前段稠密层与后段 MoE 的切换 | 待建模 |
| 3 | [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) | 复用 GQA 和专家模块 | 候选 |
| 3 | [Kimi K2 Base](https://huggingface.co/moonshotai/Kimi-K2-Base/raw/main/config.json)、[GLM-4.5](https://huggingface.co/zai-org/GLM-4.5/raw/main/config.json) | 扩展国内厂商与专家布局 | 候选 |

每份配置中的 source.url 链接到参数来源。GPT-3 的字段从论文转写，未指定稠密和局部稀疏注意力的起始次序。多模态配置只摘录文本部分。DeepSeek-V4 的 44 项压缩设置保留原顺序，场景只使用前 43 项。模型按教学价值选取，不保证覆盖各厂商最新发布。

总览中每层左半为注意力，右半为前馈。紫色分块代表专家组，展开层才按实际专家数绘制。几何尺寸、残差和归一化路径是统一教学简图，未展开超连接、视觉编码器和额外预测层。没有运行权重或采集激活值。

## 新增文本主干快照

本轮查阅各发布方 Hugging Face 模型卡与 config.json。各本地 JSON 的 source.url 指向上游配置，main 可变，尚未锁定提交。schedule 为逐层归一化结果。first_k_dense_replace 表示起始稠密层数，零表示直接进入 MoE。无稠密段时 intermediate_size 的零值表示不适用。专家数量统一使用 n_routed_experts 等字段。

|快照|核对依据与简化|
|---|---|
|[Qwen4](qwen4-35b-a3b/model.json)|[架构说明](https://huggingface.co/blog/qwen4) 与 layer_types，full_attention 映射为 QSA。省略 PLE，残差四路合并。|
|[DeepSeek-V4.1](deepseek-v41-flash/model.json)|[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 的 20+20 分段。CSA2 为机制总称，阶段内尚未区分索引复用模式。|
|[GLM-5.4](glm-54/model.json)|[配置](https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json) 的 loop 字段和 indexer_types。物理层 26+28+24，循环段执行两次。|
|[Kimi K3](kimi-k3/model.json)|[模型卡](https://huggingface.co/moonshotai/Kimi-K3) 与 linear_attn_config 的一基层号。69 层 KDA 和 24 层 Gated MLA。|
|[MiniMax M3](minimax-m3/model.json)|[配置](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json) 的 moe_layer_freq、num_local_experts 和 sparse_disable_index_value，仅保留标志差异。|
|[MiMo V2.5](mimo-v25/model.json)|[模型卡](https://huggingface.co/XiaomiMiMo/MiMo-V2.5) 与 hybrid_layer_pattern，1 为滑窗，0 为全局。共享专家配置为空时不绘制。|

## Qwen4 教程依据

2026-12-30 核对 Qwen 官方博客与模型卡：文本主干为 10 个「3 层 Gated DeltaNet + 1 层 QSA」周期。DeltaNet 更新固定大小的状态，不保存逐 Token 的 KV 缓存；QSA 索引器把上下文每 4 个 Token 分组并平均键，每个查询最多选 512 组，约 2048 个 Token。每个 Token 的 2048 维嵌入复制为四条残差流，由门控混合后进入各块。教程中的状态网格、候选分组与数值均为缩小示意，未绘制 PLE、MTP 与视觉编码器。

## 首个模型的几何约束

[Qwen3-8B 官方配置](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json)使用 36 层，隐藏宽度 4096。省略批次维，T 表示序列长度。

| 对象 | 实际形状或关系 |
| --- | --- |
| 单层输入和输出 | T × 4096 |
| Q | T × 32 × 128 |
| K、V 各自 | T × 8 × 128 |
| GQA | 每 4 个查询头共享 1 个键头和 1 个值头 |
| FFN 中间宽度 | 12288 |
| 最后位置的词表投影 | 151936 个 logits |

上表按官方字段推导，仅适用于此版本。不得把隐藏宽度等于查询头数乘头维度作为所有模型的通用假设。

## 接入流程

1. 新增 models/模型标识/model.json，目录名与 id 一致。使用小写英文、数字和连字符。首版格式见已有配置。
2. source 记录官方模型标识和配置链接。当前 main 是可变引用，入库数值为本地快照。发布前尽量锁定上游提交并复核。config 仅摘录使用的字段，保持上游命名。
3. 遇到新架构先扩充校验、场景组件和测试。不要把 MLA 直接套成 GQA。模型专属的抽样比例与示例数字留在教程层。
4. 运行离线检查，补充模型专属维度断言。实现界面后验证总览、层边界、章节定位和模型切换。
