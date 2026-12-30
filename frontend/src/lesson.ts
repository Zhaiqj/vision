export type TourStep = {
  /** 场景中的目标标识，对应 scene.ts 里的 target。 */
  target: string
  title: string
  text: string
  /** 该步骤聚焦的物理层，省略表示不改变当前层。 */
  layer?: number
}

export const tokens=['今天','天气','很','好']

/** Qwen3-8B 的 12 步教学：从嵌入走到采样。 */
export const tour: TourStep[]=[
  {target:'embed',title:'01 · 输入与嵌入',text:'示意切分，跟踪末位置「好」。查表得到 4096 维向量；实际分词可能不同。'},
  {target:'input',title:'02 · 第 1 层输入',text:'为残差保留输入，主路径先归一化。',layer:0},
  {target:'norm1',title:'03 · RMSNorm',text:'按均方根缩放，再乘以学习到的权重。',layer:0},
  {target:'attention',title:'04 · 分组查询注意力',text:'投影出 Q、K、V。Q、K 经归一化和 RoPE 旋转。点开 GQA，看看「好」能读取哪些位置。',layer:0},
  {target:'add1',title:'05 · 第一次相加',text:'将注意力的输出投影加回原始输入。紫线表示保留的输入。',layer:0},
  {target:'norm2',title:'06 · 再次归一化',text:'第二次残差从这里分出，归一化后的向量进入前馈网络。',layer:0},
  {target:'ffn',title:'07 · SwiGLU',text:'两个投影分别产生门和内容。在 12288 维空间逐项相乘，再投影回 4096 维。',layer:0},
  {target:'add2',title:'08 · 第二次相加',text:'把前馈结果加回第一次相加的结果，得到本层输出。',layer:0},
  {target:'rest',title:'09 · 第 2 至 36 层',text:'后续层执行同类运算，各层参数不同。红色显示剩余层。'},
  {target:'final',title:'10 · 最终归一化',text:'取最后一个位置的归一化表示，用它预测下一个 Token。'},
  {target:'head',title:'11 · 词表投影',text:'LM Head 得到 151936 个分数。对分数做 softmax 后可采样下一项。'},
  {target:'head',title:'12 · 再生成一步',text:'假设采样到「！」，将它追加到序列。下一轮可复用前缀的 KV 缓存。此处仅演示流程。'}
]

/** Qwen4-35B-A3B 的 12 步教学：走完第一个「3 层 DeltaNet + 1 层 QSA」周期。 */
export const qwen4Tour: TourStep[]=[
  {target:'embed',title:'01 · 输入与四条残差流',text:'示意切分，跟踪「好」。查表得到 2048 维向量，并复制成四条残差流，后续每条流独立累积。'},
  {target:'input',title:'02 · 第 1 层 · 门控混合',text:'四条残差流先做 RMSNorm，再由学习到的门控混合成一条输入，送进 Gated DeltaNet。',layer:0},
  {target:'attention',title:'03 · 第 1 层 · DeltaNet 状态更新',text:'状态大小固定，不随序列增长。当前 Token 的键与旧状态比较，按差值改写状态：旧信息衰减，新信息写入。',layer:0},
  {target:'attention',title:'04 · 第 2 层 · 状态继续改写',text:'第 2 层重复同样的状态更新。此层还挂有 n-gram 嵌入表（PLE），为邻近 Token 补充模式，图中省略。',layer:1},
  {target:'attention',title:'05 · 第 3 层 · 三层线性注意力',text:'第 3 层再次改写同一份上下文摘要。三层 DeltaNet 都不保存逐 Token 的 KV 缓存，只保留固定状态。',layer:2},
  {target:'attention',title:'06 · 第 4 层 · QSA 索引器分组',text:'索引器把上下文每 4 个 Token 分成一组，对组内键取平均，再为当前查询挑选最多 512 组。',layer:3},
  {target:'attention',title:'07 · 第 4 层 · 稀疏读取',text:'注意力只读取选中的组，最多 2048 个 Token。16 个查询头共享 2 组键值，KV 缓存只在这一层保存。',layer:3},
  {target:'ffn',title:'08 · 第 4 层 · MoE 路由',text:'每个 Token 从 256 个路由专家中选 8 个，另有 1 个共享专家始终参与。',layer:3},
  {target:'add2',title:'09 · 第 4 层 · 门控写回',text:'块输出按门控缩放后加回四条残差流，每条流的缩放系数独立学习。',layer:3},
  {target:'input',title:'10 · 第 5 层 · 新周期开始',text:'第 5 层回到 DeltaNet。「3 层线性注意力 + 1 层稀疏注意力」的周期在 40 层里重复 10 次。',layer:4},
  {target:'final',title:'11 · 最终归一化',text:'取最后一个位置的表示，做输出前的最终归一化。'},
  {target:'head',title:'12 · 词表投影与采样',text:'LM Head 输出词表分数，softmax 后采样下一个 Token。此处只演示流程。'}
]

/** 按模型注册教程。新增模型时在这里挂载，复用同一套播放与回退逻辑。 */
export const tutorials: Record<string, TourStep[]> = {
  'qwen3-8b': tour,
  'qwen4-35b-a3b': qwen4Tour,
}

export function weights(q:number,group:number,row:number){
  // Deterministic two-dimensional example, shared keys per group.
  const x=Math.sin(q+row), y=Math.cos(q-row)
  const scores=tokens.map((_,j)=>j>row?0:Math.exp((x*Math.cos(group+j)+y*Math.sin(group-j))/Math.SQRT2))
  const sum=scores.reduce((a,b)=>a+b)
  return scores.map(v=>v/sum)
}
