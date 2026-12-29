# 模型目录

这里记录可复核的架构事实。配置入库、三维场景完成和教程完成是三个不同状态。

| 优先级 | 模型 | 用途 | 状态 |
| --- | --- | --- | --- |
| 1 | [Qwen3-8B](qwen3-8b/model.json) | 先完整呈现一个稠密模型与分组查询注意力 | 已录入配置 |
| 2 | [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json) | 验证 MLA、前段稠密层与后段 MoE 的切换 | 待建模 |
| 3 | [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) | 复用 GQA 和专家模块 | 候选 |
| 3 | [Kimi K2 Base](https://huggingface.co/moonshotai/Kimi-K2-Base/raw/main/config.json)、[GLM-4.5](https://huggingface.co/zai-org/GLM-4.5/raw/main/config.json) | 扩展国内厂商与专家布局 | 候选 |

DeepSeek-R1 接入前核对具体版本与 V3 的结构差异，蒸馏版按实际骨干分类。Llama 3、GPT-3 仅在能补充典型结构时加入。未公开的内部参数不猜测。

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
