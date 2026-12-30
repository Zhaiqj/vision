export const tokens=['今天','天气','很','好']
export const tour=[
  ['embed','01 · 输入与嵌入','示意切分，跟踪末位置「好」。查表得到 4096 维向量；实际分词可能不同。'],
  ['input','02 · 第 1 层输入','为残差保留输入，主路径先归一化。'],
  ['norm1','03 · RMSNorm','按均方根缩放，再乘以学习到的权重。'],
  ['attention','04 · 分组查询注意力','投影出 Q、K、V。Q、K 经归一化和 RoPE 旋转。点开 GQA，看看「好」能读取哪些位置。'],
  ['add1','05 · 第一次相加','将注意力的输出投影加回原始输入。粉色分支表示保留的输入。'],
  ['norm2','06 · 再次归一化','第二次残差从这里分出，归一化后的向量进入前馈网络。'],
  ['ffn','07 · SwiGLU','两个投影分别产生门和内容。在 12288 维空间逐项相乘，再投影回 4096 维。'],
  ['add2','08 · 第二次相加','把前馈结果加回第一次相加的结果，得到本层输出。'],
  ['rest','09 · 第 2 至 36 层','后续层执行同类运算，各层参数不同。这里折叠展示剩余层。'],
  ['final','10 · 最终归一化','取最后一个位置的归一化表示，用它预测下一个 Token。'],
  ['head','11 · 词表投影','LM Head 得到 151936 个分数。对分数做 softmax 后可采样下一项。'],
  ['head','12 · 再生成一步','假设采样到「！」，将它追加到序列。下一轮可复用前缀的 KV 缓存。此处仅演示流程。']
] as const

export function weights(q:number,group:number,row:number){
  // Deterministic two-dimensional example, shared keys per group.
  const x=Math.sin(q+row), y=Math.cos(q-row)
  const scores=tokens.map((_,j)=>j>row?0:Math.exp((x*Math.cos(group+j)+y*Math.sin(group-j))/Math.SQRT2))
  const sum=scores.reduce((a,b)=>a+b)
  return scores.map(v=>v/sum)
}
