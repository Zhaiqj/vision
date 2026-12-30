import {useState} from 'react'
import type {Model} from './model'
import {tokens} from './lesson'

export function Experts({c,close}:{c:Model['config'],close:()=>void}){
  const [token,choose]=useState(3)
  const total=c.n_routed_experts!, k=c.num_experts_per_tok!
  // Illustrate top-k selection without claiming a model-specific router or weights.
  const ranking=Array.from({length:total},(_,i)=>({i,score:(1+Math.sin((i+1)*(token+1)*1.357+Math.cos(i)))/2}))
    .sort((a,b)=>b.score-a.score)
  const selected=new Set(ranking.slice(0,k).map(x=>x.i))
  return <article className="heads" onKeyDown={e=>{if(e.key==='Escape')close()}}>
    <div className="row"><small>MoE / 专家路由</small><button autoFocus onClick={close}>返回单层 ×</button></div>
    <h2>从 {total} 个路由专家里选 {k} 个</h2>
    <p>选择一个位置，观察入选的紫色方格。专家数量取自配置，切分与分数为教学示例，省略实际路由策略。</p>
    <div className="queries">{tokens.map((t,i)=><button key={t} aria-pressed={token===i} onClick={()=>choose(i)}>{t}</button>)}</div>
    <h3>路由分数 → Top {k}</h3>
    <div className="pool">{Array.from({length:total},(_,i)=><span key={i} title={'专家 '+(i+1)} className={selected.has(i)?'lit':''}/>)}</div>
    <p>「{tokens[token]}」选中 {Array.from(selected,i=>'E'+(i+1)).join('、')}</p>
    <center>路由专家加权合并{c.n_shared_experts?' ＋ 共享专家 × '+c.n_shared_experts:''}</center>
    <p>{c.n_shared_experts?'共享专家处理每个位置，不占用上面的路由名额。':'配置中未列出共享专家。'}</p>
  </article>
}
