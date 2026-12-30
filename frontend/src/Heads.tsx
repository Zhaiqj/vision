import {useState} from 'react'
import type {Model} from './model'
import {tokens,weights} from './lesson'

export function Heads({c,close}:{c:Model['config'],close:()=>void}){
  const [q,pick]=useState(0), [row,read]=useState(3)
  const count=c.num_key_value_heads, size=c.num_attention_heads/count, group=Math.floor(q/size)
  const dim=c.head_dim?' × '+c.head_dim:''
  return <article className="heads" onKeyDown={e=>{if(e.key==='Escape')close()}}>
    <div className="row"><small>GQA / 分组查询</small><button autoFocus onClick={close}>返回单层 ×</button></div>
    <h2>Q{group*size+1}–Q{(group+1)*size} 共享 K{group+1} 和 V{group+1}</h2>
    <p>Q · T × {c.num_attention_heads}{dim}　 K、V 各 · T × {count}{dim}　 T 为序列长度</p>
    <div className="groups">{Array.from({length:count},(_,g)=>
      <button key={g} aria-pressed={group===g} onClick={()=>pick(g*size)}>KV {g+1}</button>)}</div>
    <div className="queries">{Array.from({length:size},(_,j)=>{
      const index=group*size+j
      return <button key={index} aria-pressed={q===index} onClick={()=>pick(index)}>Q{index+1}</button>
    })}</div>
    <svg viewBox="0 0 400 28" width="100%" height="32" preserveAspectRatio="none">
      {Array.from({length:size},(_,j)=><path key={j} d={'M'+400*(j+.5)/size+' 0 Q200 35 200 25'} stroke={q%size===j?'#067769':'#afcbc8'} strokeWidth="2" fill="none"/>)}
    </svg>
    <center>K{group+1} · 匹配位置　／　V{group+1} · 提供内容</center>
    <h3>Q{q+1} 的注意力权重</h3>
    <p>二维教学向量计算，非模型激活。点选一行，查看当前位置对前缀的权重。</p>
    <div className="matrix"><span/>{tokens.map(t=><span key={t}>{t}</span>)}</div>
    {tokens.map((t,i)=><button key={t} className="matrix" aria-pressed={row===i} onClick={()=>read(i)}>
      {t}{weights(q,group,i).map((w,j)=><span key={j} style={{background:'rgba(23,166,143,'+w*.75+')'}}>{j>i?'—':(w*100).toFixed(1)+'%'}</span>)}
    </button>)}
    <p>「{tokens[row]}」可读取 {tokens.slice(0,row+1).join('、')}。横线表示未来位置已屏蔽。用这行权重对 V{group+1} 加权求和。</p>
  </article>
}
