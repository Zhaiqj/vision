export type Model = {
  id: string
  name: string
  source: {url: string}
  config: {
    model_type: string
    num_hidden_layers: number
    hidden_size: number
    num_attention_heads: number
    num_key_value_heads: number
    intermediate_size: number
    first_k_dense_replace?: number
    n_routed_experts?: number
    n_shared_experts?: number
    num_experts_per_tok?: number
    full_attention_interval?: number
    linear_num_key_heads?: number
    linear_num_value_heads?: number
    compress_ratios?: number[]
    num_hash_layers?: number
    schedule?: string[]
    head_dim?: number
    vocab_size?: number
    encoder_layers?: number
    loop_layers?: number
    loop_prelude_layers?: number
    loop_cycles?: number
    sliding_window?: number
    hc_count?: number
    linear_key_head_dim?: number
    linear_value_head_dim?: number
    indexer_budget?: number
    indexer_compress_ratio?: number
    indexer_head_dim?: number
    indexer_kv_heads?: number
    indexer_n_heads?: number
    kv_lora_rank?: number
  }
}

export function describe(c: Model['config'], i: number) {
  const moe = !!c.n_routed_experts && i >= (c.first_k_dense_replace ?? 0)
  const ratio = c.compress_ratios?.[i]
  const linear = c.full_attention_interval && (i+1) % c.full_attention_interval !== 0
  let attention = 'GQA', note = `每 ${c.num_attention_heads / c.num_key_value_heads} 个查询头共享一组键和值，共 ${c.num_key_value_heads} 组。`
  if (c.schedule) {
    attention=c.schedule[i]
    const notes:Record<string,string>={
      DeltaNet:'Gated DeltaNet 将历史信息写入固定大小的状态。键头 '+c.linear_num_key_heads+' 个，值头 '+c.linear_num_value_heads+' 个。',
      QSA:'每 '+c.indexer_compress_ratio+' 个位置组成一组，索引器先选组，再读取组内各位置。末尾不足一组时单独保留。',
      KDA:'Kimi Delta Attention 递推更新记忆。切到 Gated MLA 层时再做全局检索。',
      'Gated MLA':'带门控的多头潜在注意力。可对比本模型最后两层。',
      CSA2:(i<c.encoder_layers!?'因果编码器':'解码器')+' · 全局 KV 来自编码器末端。图中省略了跨层索引共享。',
      'Full index':'本层使用完整索引器。图中显示物理层号。',
      'Shared index':'本层共享索引。图中显示物理层号。',
      Global:'全局注意力可以读取整个可见前缀。',
      SWA:'滑动窗口只读取邻近位置，窗口大小为 '+c.sliding_window+'。',
    }
    note=notes[attention]??'稀疏注意力配置中 sparse_disable_index_value 为 '+attention.slice(-1)+'。这里仅区分配置标志。'
  } else if (c.model_type === 'gpt3') {
    attention = 'MHA'
    note = '多头注意力交替使用稠密与局部稀疏模式。论文未标明起始顺序，这里统一显示。'
  } else if (linear) {
    attention = 'Linear'
    note = `线性注意力使用 ${c.linear_num_key_heads} 个键头与 ${c.linear_num_value_heads} 个值头。每第 ${c.full_attention_interval} 层切换到完整注意力。`
  } else if (ratio !== undefined) {
    attention = ratio ? 'KV ×1/' + ratio : 'Window'
    note = ratio ? `本层的键值压缩比为 ${ratio}，对比相邻层的压缩方式。` : '本层使用滑动窗口，未启用键值压缩。'
  } else if (c.kv_lora_rank) {
    attention = c.model_type === 'glm_moe_dsa' ? 'DSA' : 'MLA'
    note = `键值信息投影到 ${c.kv_lora_rank} 维潜在空间。`
  }
  const ffn = moe ? 'MoE' : 'FFN'
  const feed = moe ? `${i < (c.num_hash_layers ?? 0) ? '哈希选取' : '路由选取'} ${c.num_experts_per_tok} / ${c.n_routed_experts} 个专家。${c.n_shared_experts ? "另有 "+c.n_shared_experts+" 个共享专家。" : ""}`
    : c.intermediate_size ? `前馈网络将中间维度扩展到 ${c.intermediate_size}，再投影回 ${c.hidden_size} 维。` : '前馈网络在每个位置独立变换向量。'
  return {attention, note, ffn, feed, moe}
}
