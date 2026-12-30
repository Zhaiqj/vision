import {Experts} from './Experts'
import {useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {describe,type Model} from './model'
import {mount} from './scene'
import './style.css'
import {tutorials,tokens} from './lesson'
import {Heads} from './Heads'
import {Flow} from './Flow'
import {Mechanism} from './Mechanism'
const recent=['qwen4-35b-a3b','deepseek-v41-flash','glm-54','kimi-k3','minimax-m3','mimo-v25']

function tone(a:string){
  if(a.includes('128')||a==='QSA'||a==='Linear'||a==='Full index'||a==='Shared index'||a==='SWA'||a==='Gated MLA')return '#4d9bff'
  if(a==='DeltaNet'||a==='KDA'||a==='Global'||a==='MHA'||a==='GQA'||a==='Window')return '#1fd6ae'
  return '#b07cff'
}

function Distribution({c}:{c:Model['config']}){
  const counts=new Map<string,number>()
  for(let i=0;i<c.num_hidden_layers;i++){const a=describe(c,i).attention;counts.set(a,(counts.get(a)??0)+1)}
  return <div className="dist">
    <div className="dist-bar">{[...counts].map(([k,v])=><i key={k} style={{width:v/c.num_hidden_layers*100+'%',background:tone(k)}}/>)}</div>
    <div className="dist-legend">{[...counts].map(([k,v])=><span key={k}><i style={{background:tone(k)}}/>{k} · {v} 层</span>)}</div>
  </div>
}

function Minimap({c,layer,pick}:{c:Model['config'];layer:number;pick:(i:number)=>void}){
  return <div className="minimap" role="group" aria-label="层导航">
    {Array.from({length:c.num_hidden_layers},(_,i)=>{
      const a=describe(c,i).attention, t=tone(a)
      return <button key={i} data-k={t==='#4d9bff'?'blue':t==='#b07cff'?'violet':'teal'}
        aria-label={'第 '+(i+1)+' 层 · '+a} aria-pressed={layer===i} onClick={()=>pick(i)}/>
    })}
  </div>
}

async function get<T>(path:string,signal:AbortSignal):Promise<T>{
  const response=await fetch('/api/models'+path,{signal})
  if(!response.ok)throw Error()
  return response.json()
}

function Scene({model,lesson,autostart}:{model:Model,lesson:()=>void,autostart:boolean}){
  const [index,jump]=useState(autostart?0:-1)
  const [playing,play]=useState(autostart)
  const [heads,showHeads]=useState<false|'GQA'|'MoE'>(false)
  const [mech,showMech]=useState<false|'DeltaNet'|'QSA'>(false)
  const [attn,setAttn]=useState(false)
  const tour=tutorials[model.id]??[]
  const step=tour[index]
  const inspect=(type:'GQA'|'MoE')=>{play(false);showMech(false);showHeads(type)}
  function explore(i:number){play(false);jump(-1);showHeads(false);showMech(false);set(i)}
  function go(i:number,auto=false){
    showHeads(false)
    showMech(false)
    play(auto && i<tour.length-1)
    jump(i)
    set(tour[i]?.layer??-1)
  }
  useEffect(()=>{
    if(!playing)return
    const timer=setTimeout(()=>go(index+1,true),6500)
    return ()=>clearTimeout(timer)
  },[playing,index])
  useEffect(()=>{
    const onKey=(e:KeyboardEvent)=>{
      if(index<0||!tour.length)return
      if(e.target instanceof HTMLSelectElement||e.target instanceof HTMLButtonElement)return
      if(e.code==='Space'){e.preventDefault();playing?play(false):go(index===tour.length-1?0:index,true)}
      if(e.key==='ArrowRight'){e.preventDefault();go(Math.min(tour.length-1,index+1))}
      if(e.key==='ArrowLeft'){e.preventDefault();go(Math.max(0,index-1))}
    }
    window.addEventListener('keydown',onKey)
    return ()=>window.removeEventListener('keydown',onKey)
  },[index,playing])

  const [layer,set]=useState(-1)
  const [error,fail]=useState(false)
  const host=useRef<HTMLDivElement>(null)
  const view=useRef<ReturnType<typeof mount>|null>(null)
  const c=model.config,n=c.num_hidden_layers
  const {attention,note,ffn,feed}=describe(c,Math.max(0,layer))
  useEffect(()=>{
    try{
      const scene=mount(host.current!,c,explore,inspect,()=>play(false))
      view.current=scene
      return scene.destroy
    }catch(e){console.error(e);fail(true)}
  },[c])
  useEffect(()=>{setAttn(false);view.current?.setLayer(layer)},[layer])
  useEffect(()=>{view.current?.focus(step?.target??'')},[index,layer])
  const variants=Array.from(new Set(c.schedule))
  const intro=c.loop_layers?String(c.loop_prelude_layers)+' 层前段 → '+c.loop_layers+' 层循环 '+c.loop_cycles+' 次 → '+(n-c.loop_layers-c.loop_prelude_layers!)+' 层尾段。按物理层编号。':
    c.encoder_layers?'前 '+c.encoder_layers+' 层为因果编码器，后 '+(n-c.encoder_layers)+' 层为解码器。':
    c.hc_count?'每四层有三层 Gated DeltaNet 和一层 QSA。四路残差合并示意。点击紫色专家阵列所在层，再点阵列查看路由。':
    c.model_type==='kimi_linear'?'蓝色为 Gated MLA，其余为 KDA。AttnRes 仅标出合并位置。':''
  const chips:[string,string][]=[]
  if(c.num_key_value_heads && c.num_key_value_heads!==c.num_attention_heads)chips.push([String(c.num_key_value_heads),'KV 头'])
  if(c.head_dim)chips.push([String(c.head_dim),'头维度'])
  if(c.n_routed_experts){chips.push([String(c.n_routed_experts),'专家'],[String(c.num_experts_per_tok),'激活'])}
  if(c.first_k_dense_replace)chips.push([String(c.first_k_dense_replace),'稠密层'])
  if(c.vocab_size)chips.push([String(c.vocab_size),'词表'])
  return <main className={step?"tour":""}>
    <aside>
      <small className="eyebrow">01 / ARCHITECTURE</small>
      <h1>{model.name}</h1>
      <p className="sub">文本主干 · 结构示意 · 可交互三维场景</p>
      <div className="metrics">
        <div><b>{n}</b><span>层数</span></div>
        <div><b>{c.hidden_size}</b><span>隐藏维度</span></div>
        <div><b>{c.num_attention_heads}</b><span>{c.linear_num_value_heads?'完整/稀疏头':'注意力头'}</span></div>
      </div>
      {chips.length>0 && <div className="chips">{chips.map(([v,k])=><span className="chip" key={k}><b>{v}</b> {k}</span>)}</div>}
      <Distribution c={c}/>
      {tour.length?step?<div className="lesson">
        <div className="row"><small>教学示意 · {index+1} / {tour.length}</small><button onClick={()=>explore(-1)}>退出</button></div>
        <div className="tokens">{tokens.map(t=><span key={t}>{t}</span>)}{index===tour.length-1 && <span>！</span>}</div>
        <select aria-label="教学步骤" value={index} onChange={e=>go(+e.target.value)}>{tour.map((t,i)=><option key={i} value={i}>{t.title}</option>)}</select>
        <p aria-live="polite">{step.text}</p>
        <div className="row">
          <button disabled={!index} onClick={()=>go(index-1)}>上一步</button>
          <button onClick={()=>playing?play(false):go(index===tour.length-1?0:index,true)}>{playing?'暂停':index===tour.length-1?'重播':'播放'}</button>
          <button disabled={index===tour.length-1} onClick={()=>go(index+1)}>下一步</button>
        </div>
      </div>:<button className="primary" onClick={()=>go(0,true)}>▶　跟踪一个 Token · {tour.length} 步</button>:
        <button className="primary" onClick={lesson}>进入 Qwen3-8B 教学 →</button>}
      <div className="row"><h2>{layer<0?'结构总览':'第 '+(layer+1)+' 层'}</h2>
        <button className="ghost" onClick={()=>explore(layer<0?0:-1)}>{layer<0?'展开第一层 ↗':'返回总览 ↙'}</button></div>
      <p>{layer<0?'沿箭头从下往上读，每层先看左侧注意力，再看右侧前馈网络。悬停查看模块，点击展开该层。':'从下往上读。右侧紫色箭头表示残差旁路，＋ 表示合并。'}</p>
      {intro && <p>{intro}</p>}
      {variants.length>1 && <div className="variants">{variants.map((t,i)=><button key={t} onClick={()=>explore(c.schedule!.indexOf(t))}><i className={i?'blue':'dot'}/>{t} ↗</button>)}</div>}
      <Minimap c={c} layer={layer} pick={explore}/>
      {attention==='GQA' && layer>=0 && <button className="primary" onClick={()=>inspect('GQA')}>展开 Q / K / V 分组 ↗</button>}
      {layer>=0 && attention==='DeltaNet' && <button className="primary" onClick={()=>{play(false);showMech('DeltaNet')}}>展开状态更新 ↗</button>}
      {layer>=0 && attention==='QSA' && <button className="primary" onClick={()=>{play(false);showMech('QSA')}}>查看候选筛选 ↗</button>}
      {layer>=0 && ffn==='MoE' && <button className="primary" onClick={()=>inspect('MoE')}>查看专家路由 ↗</button>}
      {layer>=0 && !attn && <button className="primary" onClick={()=>{play(false);setAttn(true);view.current?.showAttention()}}>展开注意力结构 ↗</button>}
      {attn && <button className="ghost" onClick={()=>{setAttn(false);view.current?.hideAttention()}}>返回单层 ×</button>}
      <h3><i className="dot"/>{layer<0?'首层 · ':''}{attention} 注意力</h3><p>{note}</p>
      <h3><i className={ffn==='MoE'?'violet':'amber'}/>{ffn} 前馈网络</h3><p>{feed}</p>
      {layer<0 && !!c.first_k_dense_replace && <p>从第 {c.first_k_dense_replace+1} 层切换为 MoE 专家网络。</p>}
      <a href={model.source.url} target="_blank" rel="noreferrer">查看参数来源 ↗</a>
    </aside>
    <section>
      <div ref={host} className="stage" />
      <div className="tools"><div className="tooltitle"><small>{layer<0?'OVERVIEW':'LAYER '+(layer+1)+' / '+n}</small><span>拖动旋转 · 滚轮缩放 · 右键平移</span></div>
        <div className="toolbtns">{layer>=0 && <button onClick={()=>explore(-1)}>← 总览</button>}<button onClick={()=>{play(false);view.current?.reset()}}>↺ 复位视角</button></div></div>
      {error && <div className="error">三维渲染失败，请检查 WebGL 2 支持后刷新。</div>}
      {heads==='MoE' && <Experts c={c} close={()=>showHeads(false)}/>}
      {heads==='GQA' && <Heads c={c} close={()=>showHeads(false)}/>}
      {mech && <Mechanism kind={mech} c={c} close={()=>showMech(false)}/>}
      <Flow c={c} target={step?.target??''} index={index} total={tour.length} layer={layer} onStack={()=>explore(layer<0?0:-1)}/>
      <footer>{variants.length?variants.map((t,i)=><span key={t}><i className={i?'blue':'dot'}/>{t}　</span>):<><i className="dot"/>注意力　</>}{(c.compress_ratios || c.full_attention_interval) && <><i className="blue"/>{c.compress_ratios?'128 倍压缩':'线性注意力'}　</>}
      <i className="amber"/>稠密投影{c.n_routed_experts && <>　<i className="violet"/>专家阵列</>}</footer>
    </section>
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
    <header><strong><em>◈</em> VISION</strong><span>大模型架构图解</span>
      <select aria-label="切换模型" value={model?.id??id} onChange={e=>{startLesson(false);choose(e.target.value)}}>
        {['近期架构','教学与历史版本'].map((name,i)=><optgroup key={name} label={name}>
          {list.filter(x=>recent.includes(x.id)===(i===0)).sort((a,b)=>recent.indexOf(a.id)-recent.indexOf(b.id)).map(x=><option key={x.id} value={x.id}>{x.name}</option>)}
        </optgroup>)}</select>
      <a href="https://github.com/Zhaiqj/vision">GitHub ↗</a>
    </header>
    {error?<div className="error">无法读取模型，请检查后端服务。 <button onClick={()=>attempt(retry+1)}>重试</button></div>
      :model?<Scene key={model.id} model={model} autostart={auto && !!tutorials[model.id]} lesson={()=>{startLesson(true);choose('qwen3-8b')}}/>:<div className="error">正在载入模型…</div>}
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)
