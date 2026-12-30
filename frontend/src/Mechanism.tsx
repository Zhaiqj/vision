import {useEffect,useState} from 'react'
import type {Model} from './model'
import {tokens} from './lesson'

function StatePanel(){
  const [step,setStep]=useState(0)
  useEffect(()=>{
    const id=setInterval(()=>setStep(s=>(s+1)%16),700)
    return ()=>clearInterval(id)
  },[])
  return <>
    <h2>固定大小的状态，逐 Token 改写</h2>
    <p>状态矩阵不随上下文变长。读取每个 Token 时，先按门控衰减旧状态，再用当前键与旧状态的差值修正写入。</p>
    <div className="stategrid" aria-hidden="true">{Array.from({length:16*8},(_,i)=>{
      const col=i%16, row=Math.floor(i/16)
      return <span key={i} className={col===step?'lit':''} style={{opacity:col===step?1:.2+.5*((row*7+col*3)%5)/5}}/>
    })}</div>
    <p>示意：16 × 8 网格代表状态的一小部分，实际维度由头数与头维度决定，未按真实尺寸绘制。</p>
  </>
}

function SparsePanel(){
  const groups=32, picked=8
  const [q,setQ]=useState(0)
  const score=(g:number)=>(1+Math.sin((g+1)*1.7+q*.9))/2
  const chosen=new Set(Array.from({length:groups},(_,g)=>({g,s:score(g)})).sort((a,b)=>b.s-a.s).slice(0,picked).map(x=>x.g))
  return <>
    <h2>先分组，再挑组</h2>
    <p>索引器把上下文每 4 个 Token 分成一组，对组内键取平均，再为当前查询打分。只有得分最高的组进入注意力。</p>
    <div className="groupline" aria-hidden="true">{Array.from({length:groups},(_,g)=>
      <div key={g} className={'grp'+(chosen.has(g)?' on':'')}>{Array.from({length:4},(_,t)=><i key={t}/>)}</div>)}</div>
    <div className="queries">{tokens.map((t,i)=><button key={t} aria-pressed={q===i} onClick={()=>setQ(i)}>{t}</button>)}</div>
    <p>「{tokens[q]}」选中 {picked} / {groups} 组（演示缩小）。实际配置为最多 512 组、约 2048 个 Token，另加末尾未满的一组。</p>
  </>
}

export function Mechanism({kind,c,close}:{kind:'DeltaNet'|'QSA';c:Model['config'];close:()=>void}){
  return <article className="heads" onKeyDown={e=>{if(e.key==='Escape')close()}}>
    <div className="row"><small>{kind==='DeltaNet'?'DeltaNet / 状态更新':'QSA / 候选筛选'}</small><button autoFocus onClick={close}>返回单层 ×</button></div>
    {kind==='DeltaNet'?<StatePanel/>:<SparsePanel/>}
    <p className="fine">数值为教学示意，不是模型激活。配置来源见左下角链接。</p>
  </article>
}
