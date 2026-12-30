import {steps,type Demo} from './attention'
import type {Model} from './model'

function Heat({rows}:{rows:number[][]}){
  return <div className="heat">{rows.flat().map((x,j)=>
    <span key={j} title={x.toFixed(6)} style={{background:'rgba('+(x<0?'145,107,255':'26,203,167')+','+(.09+Math.min(.62,Math.abs(x)))+')'}}>
      {Math.abs(x)<.005?'0.00':x.toFixed(2)}
    </span>)}</div>
}
function Choice({name,current,options,change}:{name:string,current:number,options:number[],change:(v:number)=>void}){
  return <div className="setting"><h3>{name}</h3><div>{options.map(a=>
    <button key={a} aria-label={name+' '+a} aria-pressed={a===current} onClick={()=>change(a)}>{a}</button>)}</div></div>
}
type Props={
  d:Demo,c:Model['config'],step:number,jump:(i:number)=>void,
  tune:(key:'alpha'|'beta'|'budget',v:number)=>void
}
export function AttentionPanel({d,c,step,jump,tune}:Props){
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
    <div className="rail">{story.map(([name],j)=><button key={name} aria-label={name} title={name}
      aria-pressed={step===j} onClick={()=>jump(j)}>0{j+1}</button>)}</div>
    <h3>{story[step][0]}</h3>
    <div className="formula">{story[step][1]}</div>
    {d.kind==='DeltaNet'?<>
      {step===2 && <><small>读出的预测值</small><Heat rows={[d.guess]}/><small>当前值 v</small><Heat rows={[d.v]}/><small>修正量 δ</small></>}
      {step===4 && <><small>查询 q</small><Heat rows={[d.q]}/><small>读出向量</small></>}
      <Heat rows={[d.prev,d.faded,[d.delta],d.next,[d.output]][step]}/>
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
      {step===4 && <Heat rows={[d.output]}/>}
    </>}
    <p>{d.kind==='DeltaNet'?'青色为正值，紫色为负值。柱高表示绝对值。':'条形显示索引分数，百分比为入选位置的注意力权重。'}</p>
  </div>
}
