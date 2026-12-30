import {steps,type Demo} from './attention'
import type {Model} from './model'
import {fmt,frame,type Trace,type Target} from './trace'
import {useEffect,useRef} from 'react'

type PickCell=(target:Target)=>void
function Heat({rows,pick,selected}:{rows:number[][],pick?:PickCell,selected?:Target}){
  return <div className="heat">{rows.flat().map((x,j)=>{
    const style={background:'rgba('+(x<0?'145,107,255':'26,203,167')+','+(.09+Math.min(.62,Math.abs(x)))+')'}
    const value=pick?fmt(x):Math.abs(x)<.005?'0.00':x.toFixed(2)
    const row=rows.length>1?Math.floor(j/4):undefined,col=j%4
    const label=row===undefined?'输出分量 '+(col+1):'状态第 '+(row+1)+' 行第 '+(col+1)+' 列'
    return pick?<button key={j} style={style} title={label+' · '+fmt(x)} aria-label={label+' 逐项乘加'}
      aria-pressed={selected?.row===row&&selected?.col===col} onClick={()=>pick({row,col})}>{value}</button>:
      <span key={j} title={x.toFixed(6)} style={style}>{value}</span>
  })}</div>
}
function Choice({name,current,options,change}:{name:string,current:number,options:number[],change:(v:number)=>void}){
  return <div className="setting"><h3>{name}</h3><div>{options.map(a=>
    <button key={a} aria-label={name+' '+a} aria-pressed={a===current} onClick={()=>change(a)}>{a}</button>)}</div></div>
}
type Props={
  d:Demo,c:Model['config'],step:number,jump:(i:number)=>void,
  pick:PickCell,
  tune:(key:'alpha'|'beta'|'budget',v:number)=>void
}
export function AttentionPanel({d,c,step,jump,tune,pick}:Props){
  const story=steps(d)
  return <div className="lab">
    <div className="kind">LAYER LAB　/　缩小计算 · 示例数据</div>
    <h1>{d.kind==='DeltaNet'?'递推记忆':'稀疏检索'}</h1>
    {d.kind==='DeltaNet'?<>
      <p>单头状态从 {c.linear_key_head_dim} × {c.linear_value_head_dim} 缩到 4 × 4。调节当前词的门值，观察写入后的变化。</p>
      <Choice name="保留率 α" current={d.retention} options={[0,.5,.8,1]} change={v=>tune('alpha',v)}/>
      <Choice name="写入门 β" current={d.beta} options={[0,.3,.7,1]} change={v=>tune('beta',v)}/>
    </>:<>
      <p>索引器有 {c.indexer_n_heads} 个查询头和 {c.indexer_kv_heads} 个共享键头。原始预算 {c.indexer_budget} 个位置，这里缩到 {d.budget*d.size} 个。</p>
      <Choice name="选取组数" current={d.budget} options={[1,2,3,4]} change={v=>tune('budget',v)}/>
    </>}
    <div className="lab-entry">
      {d.kind==='DeltaNet'&&<button onClick={()=>pick({row:0,col:0})}>单格写入 ↗</button>}
      <button onClick={()=>pick({col:0})}>逐项乘加 ↗</button>
    </div>
    <div className="rail">{story.map(([name],j)=><button key={name} aria-label={name} title={name}
      aria-pressed={step===j} onClick={()=>jump(j)}>0{j+1}</button>)}</div>
    <h3>{story[step][0]}</h3>
    <div className="formula">{story[step][1]}</div>
    {d.kind==='DeltaNet'?<>
      {step===2 && <><small>读出的预测值</small><Heat rows={[d.guess]}/><small>当前值 v</small><Heat rows={[d.v]}/><small>修正量 δ</small></>}
      {step===4 && <><small>查询 q</small><Heat rows={[d.q]}/><small>读出向量</small></>}
      <Heat rows={[d.prev,d.faded,[d.delta],d.next,[d.output]][step]} pick={step>=3?pick:undefined}/>
      {step===3 && <><small>相对旧状态的变化</small><Heat rows={d.next.map((row,r)=>row.map((x,j)=>x-d.prev[r][j]))}/></>}
    </>:<>
      <div className="ranks">{d.groups.map(g=><div key={g.g} className={g.tail?'tail':g.keep?'kept':''}>
        <span>{g.positions[0]+1}–{g.positions.at(-1)!+1}</span>
        <em><i style={{width:100*(g.score??0)/Math.max(.01,...d.groups.map(x=>x.score??0))+'%'}}/></em>
        <span>{g.score?.toFixed(2)??'尾部'}</span>
        <span>{g.tail?'保留':g.keep?'入选':'跳过'}</span>
      </div>)}</div>
      <small>实际读取 {d.visible.length} / {d.count} 个位置</small>
      <div className="positions" style={{gridTemplateColumns:'repeat('+d.size+',1fr)'}}>{d.groups.flatMap(g=>g.positions.map(p=>{
        const weight=d.weights[d.visible.indexOf(p)]
        return <span key={p} className={g.tail?'tail':g.keep?'kept':''}>{p+1} {weight===undefined?'—':(weight*100).toFixed(1)+'%'}</span>
      }))}</div>
      {step===4 && <Heat rows={[d.output]} pick={pick}/>}
    </>}
    <p>{d.kind==='DeltaNet'?'青色为正值，紫色为负值。柱高表示绝对值。':'条形显示索引分数，百分比为入选位置的注意力权重。'}</p>
  </div>
}

export function TracePanel({d,data,step,t,pick,jump}:Pick<Props,'d'|'step'|'pick'|'jump'>&{data:Trace,t:number}){
  const term=data.terms[step]
  const f=frame(data,step,t)
  const list=useRef<HTMLDivElement>(null)
  useEffect(()=>{
    const el=list.current
    const item=el?.children[step] as HTMLElement|undefined
    if(el&&item)el.scrollTop=item.offsetTop-el.clientHeight/2+item.offsetHeight/2
  },[step])
  return <div className="lab trace">
    <div className="kind">{d.kind}　/　逐项乘加</div>
    <h1>{data.title}</h1>
    <div className="formula">{data.formula}</div>
    {d.kind==='DeltaNet'&&data.target.row!==undefined&&<Heat rows={d.next} pick={pick} selected={data.target}/>}
    <small>点击数值切换目标 · 输出向量</small>
    <Heat rows={[d.output]} pick={pick} selected={data.target}/>
    {d.kind==='DeltaNet'&&data.target.row===undefined&&
      <button className="more" onClick={()=>pick({row:step,col:data.target.col})}>追踪这一项的状态写入 ↗</button>}
    <div className="row"><h3>{term.name}</h3><small>第 {step+1} / {data.terms.length} 项</small></div>
    <div className="math">
      <div><span>{fmt(term.a)} × {fmt(term.b)}</span><strong>{f.multiply?fmt(term.product):'…'}</strong></div>
      <div><span>前项和</span><strong>{fmt(term.before)}</strong></div>
      <div><span>累计</span><strong>{f.added?fmt(term.sum):'…'}</strong></div>
    </div>
    <div ref={list} className="terms">{data.terms.map((x,j)=>
      <button key={j} onClick={()=>jump(j)} aria-pressed={step===j}><span>{x.name}</span>
        <span>{x.product>=0?'+':''}{fmt(x.product)}</span></button>)}</div>
    <p>示例数值保留四位小数，计算使用未舍入的值。</p>
  </div>
}
