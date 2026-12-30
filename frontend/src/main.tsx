import {Experts} from './Experts'
import {useEffect,useRef,useState,useMemo,useLayoutEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {describe,type Model} from './model'
import {mount} from './scene'
import './style.css'
import {tokens} from './lesson'
import {Heads} from './Heads'
import {atTime,signature} from './architecture'
import {build,type Inspect} from './graph'
import {AttentionPanel,TracePanel} from './AttentionPanel'
import {trace,traceGraph,type Target} from './trace'
import {recurrence,sparse,type Mechanism} from './attention'
const recent=['qwen4-35b-a3b','deepseek-v41-flash','glm-54','kimi-k3','minimax-m3','mimo-v25']

async function get<T>(path:string,signal:AbortSignal):Promise<T>{
  const response=await fetch('/api/models'+path,{signal})
  if(!response.ok)throw Error()
  return response.json()
}

function Scene({model,lesson,autostart}:{model:Model,lesson:()=>void,autostart:boolean}){
  const c=model.config,n=c.num_hidden_layers
  const hasLab=c.model_type==='qwen4_moe_text'
  const initial=hasLab?new URLSearchParams(location.search).get('attention'):null
  const [lab,setLab]=useState(initial==='qsa'||initial==='delta')
  const [target,setTarget]=useState<Target|undefined>(()=>{
    const focus=new URLSearchParams(location.search).get('trace')
    if(lab&&focus==='output')return {col:0}
    if(lab&&initial==='delta'&&focus==='write')return {row:0,col:0}
  })
  const [layer,setLayer]=useState(lab?c.schedule!.indexOf(initial==='qsa'?'QSA':'DeltaNet'):-1)
  const [settings,adjust]=useState({alpha:.8,beta:.7,budget:2})
  const [tutorial,setTour]=useState(autostart)
  const [token,setToken]=useState(3)
  const [modal,show]=useState<'GQA'|'MoE'>()
  const [running,play]=useState(()=>autostart||!matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [speed,setSpeed]=useState(1)
  const [elapsed,time]=useState(0)
  const [collapsed,fold]=useState(false)
  const [error,fail]=useState(false)
  const host=useRef<HTMLDivElement>(null)
  const view=useRef<ReturnType<typeof mount>|null>(null)
  const clock=useRef(0)
  const demo=useMemo(()=>!lab?undefined:c.schedule![layer]==='DeltaNet'?
    recurrence(token,settings.alpha,settings.beta):sparse(c,token,settings.budget),[lab,layer,token,settings,c])
  const data=useMemo(()=>demo&&target?trace(demo,target):undefined,[demo,target])
  const graph=useMemo(()=>data?traceGraph(data,layer):build(c,layer,token,tutorial,demo),[c,layer,token,tutorial,demo,data])
  const wide=!tutorial && layer<0
  const [kind,summary]=signature(c)
  const durations=graph.stages.map(s=>s.duration)
  const total=durations.reduce((a,b)=>a+b)
  const {i,t}=atTime(durations,elapsed)
  const current=graph.stages[i]
  const layerInfo=useMemo(()=>Array.from({length:n},(_,j)=>describe(c,j)),[c])
  const variants=[...new Set(layerInfo.map(x=>x.attention))]
  const detail=layerInfo[Math.max(0,layer)]
  function seek(t:number){
    clock.current=t
    time(t)
    view.current?.seek(t,tokens[token])
  }
  function jump(j:number){
    play(false)
    seek(durations.slice(0,Math.max(0,j)).reduce((a,b)=>a+b,0)+.00001)
  }
  function explore(next:number,tour=false,inLab=false){
    setTarget(undefined)
    if(matchMedia("(max-width:760px)").matches)window.scrollTo(0,0)
    clock.current=0
    time(0)
    setLayer(next);setTour(tour);show(undefined);setLab(inLab)
    if(inLab)fold(false)
    if(tour)setToken(3)
    play(tour || !matchMedia('(prefers-reduced-motion: reduce)').matches)
  }
  function openLab(type:Mechanism){
    const start=Math.floor(Math.max(0,layer)/4)*4
    const index=detail.attention===type && layer>=0?layer:c.schedule!.indexOf(type,start)
    explore(index,false,true)
  }
  function inspect(type:Inspect){
    if(type==='DeltaNet'||type==='QSA')return openLab(type)
    play(false);show(type)
  }
  function tune(key:keyof typeof settings,v:number){
    adjust({...settings,[key]:v})
    jump(3)
  }
  function pick(next?:Target){
    window.scrollTo(0,0)
    fold(false)
    setTarget(next)
    const position=next?0:(target?.row===undefined?4:3)*4.8+.00001
    clock.current=position
    time(position)
    play(!!next&&!matchMedia('(prefers-reduced-motion: reduce)').matches)
  }
  useLayoutEffect(()=>{window.scrollTo(0,0)},[model.id])
  useLayoutEffect(()=>{
    try{
      const scene=mount(host.current!,graph,wide,(p,cell)=>{
        if(cell)pick(cell)
        else if(demo)jump(graph.stages.findIndex(s=>s.part===p))
        else if(wide)explore(p.layer)
        else if(p.inspect)inspect(p.inspect)
      },()=>play(false),lab,data)
      view.current=scene
      scene.seek(clock.current,tokens[token])
      return ()=>{scene.destroy();view.current=null}
    }catch(e){console.error(e);fail(true)}
  },[graph])
  useEffect(()=>{
    if(!running)return
    let raf=0,previous=performance.now(),last=0
    function tick(now:number){
      const next=Math.min(total,clock.current+Math.max(0,Math.min(.15,(now-previous)/1000))*speed)
      clock.current=next
      previous=now
      view.current?.seek(next,tokens[token])
      if(now-last>65||next>=total){time(next);last=now}
      if(next>=total)play(false)
      else raf=requestAnimationFrame(tick)
    }
    raf=requestAnimationFrame(tick)
    return ()=>cancelAnimationFrame(raf)
  },[graph,running,speed,total])
  const cycle=c.hc_count||c.full_attention_interval
  return <main className={collapsed?'fold':''}>
    <aside key={layer+'-'+lab+'-'+!!data}>
      {demo&&data?<TracePanel d={demo} data={data} step={i} t={t} pick={pick} jump={jump}/>:
      demo?<AttentionPanel d={demo} c={c} step={i} jump={jump} tune={tune} pick={pick}/>:<>
      <small>MODEL　/　文本主干</small>
      <h1>{model.name}</h1>
      <div className="kind">{kind}</div>
      <div className="metrics">{[[n,'物理层'],[c.hidden_size,'隐藏维度'],[c.n_routed_experts??c.num_attention_heads,c.n_routed_experts?'路由专家':'注意力头']].map(([v,k])=><div key={k}><b>{v}</b>{k}</div>)}</div>
      <p>{summary}</p>
      {hasLab&&<div className="lab-entry">
        {wide?<><button onClick={()=>openLab('DeltaNet')}>记忆更新 ↗</button><button onClick={()=>openLab('QSA')}>稀疏检索 ↗</button></>:
          <button onClick={()=>openLab(detail.attention as Mechanism)}>拆解 {detail.attention} 计算 ↗</button>}
      </div>}
      <div className="row"><h3>层分布</h3><select aria-label="跳转到层" value={layer} onChange={e=>explore(+e.target.value)}>
        <option value={-1}>总览</option>
        {layerInfo.map((l,j)=><option key={j} value={j}>L{j+1} · {l.attention}</option>)}
      </select></div>
      <div className="layers" style={{gridTemplateColumns:cycle?"repeat(8,minmax(0,1fr))":undefined}}>{layerInfo.map((l,j)=><button key={j} aria-label={'第 '+(j+1)+' 层 '+l.attention} title={'L'+(j+1)+' · '+l.attention+' / '+l.ffn}
        data-flow={wide&&current.part.layer===j} className={'v'+variants.indexOf(l.attention)+(l.moe?' moe':'')} aria-pressed={layer===j} onClick={()=>explore(j)}>{j+1}</button>)}</div>
      <div className="variants">{variants.map((v,j)=><button key={v} onClick={()=>explore(layerInfo.findIndex(l=>l.attention===v))}><i className={'v'+j}/>{v} ↗</button>)}</div>
      {wide?<button className="primary" onClick={()=>explore(0)}>展开第 1 层 <span>↗</span></button>:<>
        <button className="primary" onClick={()=>explore(-1)}>← 返回总览</button>
        {detail.attention==='GQA' && <button className="more" onClick={()=>inspect('GQA')}>查看 Q / K / V 分组 ↗</button>}
        {detail.moe && <button className="more" onClick={()=>inspect('MoE')}>查看专家路由 ↗</button>}
        <p>{detail.note} {detail.feed}</p></>}
      {!tutorial && <button className="more" onClick={()=>model.id==='qwen3-8b'?explore(0,true):lesson()}>Qwen3-8B · 12 步导览　→</button>}
      </>}
      <a href={model.source.url} target="_blank" rel="noreferrer">查看参数来源 ↗</a>
    </aside>
    <section>
      <div ref={host} className="stage"/>
      <div className="tools"><button className="collapse" aria-label={collapsed?'显示面板':'收起面板'} onClick={()=>fold(!collapsed)}>{collapsed?'☰':'‹'}</button>
        <small>{demo?'L'+(layer+1)+' · '+demo.kind:tutorial?'教学导览':wide?cycle?'首个周期 / 重复 '+n/4+' 次':'总览 / 折叠重复层':'第 '+(layer+1)+' 层 / '+n}</small>
        {data?<button className="swap" onClick={()=>pick()}>← 返回计算图</button>:demo?<><button onClick={()=>explore(layer)}>← 单层</button>
          <button className="swap" onClick={()=>openLab(demo.kind==='QSA'?'DeltaNet':'QSA')}>⇄ {demo.kind==='QSA'?'DeltaNet':'QSA'}</button></>:!wide && <button onClick={()=>explore(-1)}>← 总览</button>}
        <div className="zoom"><button aria-label="缩小" onClick={()=>view.current?.zoom(.8)}>−</button><button aria-label="放大" onClick={()=>view.current?.zoom(1.25)}>＋</button><button onClick={()=>view.current?.reset()}>↺ 复位</button></div>
      </div>
      {error && <div className="error">三维渲染失败，请检查 WebGL 2 支持后刷新。</div>}
      <div className="legend">{data?<><span>{data.title}</span><span>{i+1} / {data.terms.length} 项</span><span>从下往上读取 · 逐项乘加</span></>:demo?<><span><i/>{demo.kind==='QSA'?'入选组':'正值'}</span>
        <span><i className={demo.kind==='QSA'?'amber':'violet'}/>{demo.kind==='QSA'?'未满一组':'负值'}</span>
        <span>点击输出方块查看逐项乘加</span></>:<>
        <span><i/>注意力</span><span><i className={wide?c.n_routed_experts?'violet':'amber':detail.moe?'violet':'amber'}/>{(wide?c.n_routed_experts:detail.moe)?'专家组':'前馈'}</span><span>拖动旋转 · 滚轮缩放</span></>}</div>
    </section>
    <footer>
      <div className="sequence"><small>跟踪位置 · 教学示意</small><div>{tokens.map((t,j)=><button key={j} disabled={tutorial&&j!==3} aria-pressed={token===j} onClick={()=>{if(data&&token!==j)seek(0);setToken(j)}}>{t}</button>)}{tutorial && i===11 && ' ！'}</div></div>
      <div className="readout"><small>{String(i+1).padStart(2,"0")} / {graph.stages.length}　</small><select aria-label="播放步骤" value={i} onChange={e=>jump(+e.target.value)}>{graph.stages.map((s,j)=><option key={j} value={j}>{s.caption}</option>)}</select>
        <p>{current.part.note}</p></div>
      <div className="transport">
        <button aria-label="上一步" disabled={!i} onClick={()=>jump(i-1)}>❮</button>
        <button className="play" aria-label={running?'暂停':'播放'} onClick={()=>{if(clock.current>=total)seek(0);play(!running)}}>{running?'Ⅱ':'▶'}</button>
        <button aria-label="下一步" disabled={i===durations.length-1} onClick={()=>jump(i+1)}>❯</button>
        <select value={speed} aria-label="播放速度" onChange={e=>setSpeed(+e.target.value)}>{[.5,1,1.5,2].map(v=><option key={v} value={v}>{v}×</option>)}</select>
      </div>
      <input type="range" aria-label="流转进度" min={0} step=".001" max={total} value={elapsed} onPointerDown={()=>play(false)} onChange={e=>{play(false);seek(+e.target.value)}} style={{background:'linear-gradient(to right,#ffc667 '+elapsed/total*100+'%,#314057 0)'}}/>
    </footer>
    {modal && <div className="veil" onClick={e=>{if(e.target===e.currentTarget)show(undefined)}}>
      {modal==='GQA'?<Heads c={c} close={()=>show(undefined)}/>:<Experts c={c} token={token} choose={setToken} close={()=>show(undefined)}/>}
    </div>}
  </main>
}
function App(){
  const [auto,startLesson]=useState(false)
  const [list,options]=useState<Pick<Model,'id'|'name'>[]>([])
  const [id,choose]=useState(recent[0])
  const [model,show]=useState<Model>()
  const [retry,attempt]=useState(0)
  const [error,fail]=useState(false)
  useEffect(()=>{
    const controller=new AbortController()
    const {signal}=controller
    fail(false)
    show(undefined)
    get<typeof list>('',signal).then(items=>{
      options(items)
      return get<Model>('/'+(items.find(x=>x.id===id)??items[0]).id,signal)
    }).then(data=>{if(!signal.aborted)show(data)}).catch(()=>{if(!signal.aborted)fail(true)})
    return ()=>controller.abort()
  },[id,retry])
  return <>
    <header><strong><svg viewBox="0 0 32 32" width="31" height="31"><path fill="#77ebd4" d="M0 5h8l8 15 8-15h8L16 32Z"/><path fill="#9786fa" d="M11 3h10l-5 10Z"/></svg>VISION</strong><span>架构实验室</span>
      <select className="models" aria-label="切换模型" value={model?.id??id} onChange={e=>{startLesson(false);choose(e.target.value)}}>
        {['近期架构','教学与历史版本'].map((name,i)=><optgroup key={name} label={name}>
          {list.filter(x=>recent.includes(x.id)===(i===0)).sort((a,b)=>recent.indexOf(a.id)-recent.indexOf(b.id)).map(x=><option key={x.id} value={x.id}>{x.name}</option>)}
        </optgroup>)}</select>
      <a href="https://github.com/Zhaiqj/vision">GitHub ↗</a>
    </header>
    {error?<div className="error">无法读取模型，请检查后端服务。 <button onClick={()=>attempt(retry+1)}>重试</button></div>
      :model?<Scene key={model.id} model={model} autostart={auto && model.id==='qwen3-8b'} lesson={()=>{startLesson(true);choose('qwen3-8b')}}/>:<div className="error">正在载入模型…</div>}
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)
