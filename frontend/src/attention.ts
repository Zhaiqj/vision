import type {Model} from './model'
import {tokens} from './lesson.ts'

type Config=Model['config']
type Matrix=number[][]
export type Mechanism='DeltaNet'|'QSA'
const range=(n:number)=>Array.from({length:n},(_,i)=>i)
const dot=(a:number[],b:number[])=>a.reduce((s,x,i)=>s+x*b[i],0)
const read=(matrix:Matrix,key:number[])=>matrix[0].map((_,j)=>dot(key,matrix.map(r=>r[j])))
const vector=(i:number)=>range(4).map(j=>Math.sin((i+1)*1.7+j*1.4)+Math.cos(i*j*.93+.2))
function unit(v:number[]){
  const norm=Math.hypot(...v)||1
  return v.map(x=>x/norm)
}

// One head of the recurrent delta rule. Keep full precision until display.
export function update(prev:Matrix,k:number[],v:number[],q:number[],retention:number,beta:number){
  const faded=prev.map(row=>row.map(x=>retention*x))
  const guess=read(faded,k)
  const delta=v.map((x,j)=>beta*(x-guess[j]))
  const next=faded.map((row,i)=>row.map((x,j)=>x+k[i]*delta[j]))
  const output=read(next,q).map(x=>x/Math.sqrt(q.length))
  return {prev,faded,guess,delta,next,output}
}

export function recurrence(token:number,retention:number,beta:number){
  let prev=range(4).map(()=>[0,0,0,0])
  for(let i=0;i<=token;i++){
    const k=unit(vector(i+3)),q=unit(vector(i+7)),v=vector(i).map(x=>x*.6)
    const current=i===token
    const step=update(prev,k,v,q,current?retention:.8,current?beta:.7)
    if(current)return {kind:'DeltaNet' as const,...step,k,q,v,retention,beta,token}
    prev=step.next
  }
  throw Error('位置超出范围')
}

// Four synthetic history groups make pruning visible even in a short example.
// Use mean pooled keys and a small normalized dot product, omitting RoPE.
export function sparse(c:Config,token:number,budget:number){
  const size=c.indexer_compress_ratio!
  const history=4*size
  const count=history+token+1
  const heads=range(c.indexer_n_heads!).map(h=>unit(vector(token*5+31+h)))
  const groups=range(Math.ceil(count/size)).map(g=>{
    const positions=range(Math.min(size,count-g*size)).map(j=>g*size+j)
    const key=unit(range(4).map(j=>positions.reduce((s,i)=>s+vector(i)[j],0)/positions.length))
    const score=heads.reduce((s,q)=>s+Math.max(0,dot(q,key)),0)/Math.sqrt(key.length)
    const tail=positions.length<size
    return {g,positions,score:tail?null:score,tail}
  })
  const best=groups.filter(g=>!g.tail).sort((a,b)=>b.score!-a.score!).slice(0,budget)
  const selected=groups.map(g=>({...g,keep:g.tail||best.includes(g)}))
  const visible=selected.filter(g=>g.keep).flatMap(g=>g.positions)
  const query=unit(vector(57+token))
  const scores=visible.map(i=>dot(query,unit(vector(i+23)))/Math.sqrt(query.length))
  const exp=scores.map(x=>Math.exp(x-Math.max(...scores)))
  const sum=exp.reduce((s,x)=>s+x,0)
  const weights=exp.map(x=>x/sum)
  const values=visible.map(i=>vector(i+17))
  const output=read(values,weights)
  return {kind:'QSA' as const,groups:selected,visible,weights,values,output,size,budget,history,count,token}
}
export type Demo=ReturnType<typeof recurrence>|ReturnType<typeof sparse>
export function steps(d:Demo){
  const t='「'+tokens[d.token]+'」'
  if(d.kind==='DeltaNet')return [
    ['上一时刻','Sₜ₋₁',d.token?'读取'+t+'之前的记忆。前面的词已经写入同一张固定大小的表。':'从全零记忆开始。第一个位置还没有历史。'],
    ['衰减记忆','A = α Sₜ₋₁','保留原有数值的 '+Math.round(100*d.retention)+'%。把保留率调到零，看看旧记忆怎样消失。'],
    ['计算修正','δ = β (v − kᵀA)','用键 k 从记忆读出预测，与当前值 v 相减。写入门 β 控制修正强度。'],
    ['写入状态','Sₜ = A + k δᵀ','按键的方向把修正加到衰减后的记忆上。下一位置继续使用这张表。'],
    ['查询读出','o = qᵀSₜ / √d','用查询 q 从更新后的表读出四个数。这里展示单头的核心输出。']
  ]
  const tail=d.count%d.size
  return [
    ['可见前缀','位置 1 – '+d.count,'示意序列前置 '+d.history+' 个历史位置。当前读取到'+t+'，看不到它之后的位置。'],
    ['压缩索引键','每组 '+d.size+' 个位置','完整组各压缩出一个索引键。'+(tail?'尾部 '+tail+' 个位置单独保留。':'当前刚好凑齐整组。')],
    ['索引打分','Σ ReLU(q · k) / √d','对每组汇总各查询头的正分数。柱越高，优先级越高。'],
    ['保留候选','Top '+d.budget+' 组','按分数选出完整组，再展开为原始位置。'+(tail?'金色尾部不占筛选名额。':'所有完整组一起竞争。')],
    ['加权读取','softmax(QKᵀ / √d) V','仅对入选的 '+d.visible.length+' 个位置重算注意力权重并汇总值。索引分数只用于筛选。']
  ]
}
