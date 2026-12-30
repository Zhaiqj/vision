import type {Model} from './model'
type Config=Model['config']
export type Band={start:number,end:number,name:string,repeat?:number}

// Half-open physical layer ranges. Show the representative layer of a folded range.
export function bands(c:Config):Band[]{
  const n=c.num_hidden_layers
  const group=(start:number,end:number,name:string,repeat?:number)=>({start,end,name,repeat})
  if(c.encoder_layers){
    const e=c.encoder_layers
    return [group(0,e/2,'因果编码'),group(e/2,e,'编码输出'),group(e,e+(n-e)/2,'解码'),group(e+(n-e)/2,n,'解码输出')]
  }
  if(c.loop_layers){
    const a=c.loop_prelude_layers!,b=a+c.loop_layers
    return [group(0,c.first_k_dense_replace!,'稠密'),group(c.first_k_dense_replace!,a,'前段'),group(a,b,'循环',c.loop_cycles),group(b,n,'尾段')]
  }
  if(c.hc_count||c.full_attention_interval){
    return [0,1,2,3].map(i=>group(i,i+1,'周期'))
  }
  if(c.model_type==='kimi_linear')return [group(0,1,'稠密'),group(1,3,'KDA'),group(3,4,'全局'),group(4,n-2,'混合层'),group(n-2,n,'全局')]
  if(c.sliding_window)return [group(0,1,'全局'),group(1,5,'滑窗'),group(5,6,'全局'),group(6,n-1,'混合层'),group(n-1,n,'全局')]
  if(c.compress_ratios)return [group(0,2,'窗口'),group(2,3,'压缩'),group(3,4,'压缩'),group(4,n,'交替压缩')]
  const dense=c.first_k_dense_replace
  if(dense)return [group(0,dense,'稠密'),group(dense,Math.floor(n/2),'专家'),group(Math.floor(n/2),n,'专家')]
  return [0,1,2].map(i=>group(Math.floor(i*n/3),Math.floor((i+1)*n/3),'稠密'))
}

export function signature(c:Config){
  if(c.loop_layers)return ['循环主干', '中间 '+c.loop_layers+' 层重复执行 '+c.loop_cycles+' 次。沿右侧回路看第二轮如何回到同一组参数。']
  if(c.encoder_layers)return ['因果编解码','前 '+c.encoder_layers+' 层编码上下文，后 '+(c.num_hidden_layers-c.encoder_layers)+' 层解码。旁路将编码末端的全局 KV 提供给解码器。']
  if(c.hc_count)return ['混合注意力 · MoE','前三层递推更新状态，第 4 层用 QSA 检索上下文。每层经过专家路由，侧边四条线表示残差流。']
  if(c.model_type==='kimi_linear')return ['KDA · Gated MLA','首层为稠密网络。递推记忆与全局检索交替，最后两层连续使用 Gated MLA。']
  if(c.sliding_window)return ['滑动窗口 · 全局注意力','观察短窗口如何定期切回全局读取。窗口宽度为 '+c.sliding_window+'，从第 2 层开始使用专家。']
  if(c.compress_ratios)return ['多级 KV 压缩','开头两层只看窗口，随后切换不同的 KV 压缩比。窄块表示压缩后的表示，宽度未按比例绘制。']
  if(c.full_attention_interval)return ['线性注意力 · 稠密','每四层中，三层线性注意力更新状态，一层完整注意力访问前缀。每层使用稠密前馈。']
  if(c.model_type==='minimax_m3_vl')return ['稀疏索引 · MoE','第 4 层起切换到专家阵列。Index 0 和 1 仅表示配置中的索引标志。']
  if(c.kv_lora_rank)return [c.model_type==='kimi_k2'?'潜在注意力 · MoE':'稀疏索引 · MoE','键值经 '+c.kv_lora_rank+' 维潜在空间。前 '+c.first_k_dense_replace+' 层采用稠密前馈，随后启用专家路由。']
  if(c.model_type==='gpt3')return ['多头注意力 · 稠密','每个头使用独立的查询、键和值。这里将稠密和局部稀疏注意力合并示意。']
  return ['分组查询 · 稠密','每 '+c.num_attention_heads/c.num_key_value_heads+' 个查询头共用一组键和值。点击层内的 GQA 查看因果掩码。']
}

export function route(total:number,k:number,token:number){
  return Array.from({length:total},(_,i)=>({i,score:(1+Math.sin((i+1)*(token+1)*1.357+Math.cos(i)))/2}))
    .sort((a,b)=>b.score-a.score).slice(0,k).map(x=>x.i)
}

export function atTime(durations:number[],elapsed:number){
  let i=0
  while(i<durations.length-1 && elapsed>=durations[i]) elapsed-=durations[i++]
  return {i,t:Math.min(1,Math.max(0,elapsed/durations[i]))}
}
