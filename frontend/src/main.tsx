import {Experts} from './Experts'
import {useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {describe,type Model} from './model'
import {mount} from './scene'
import './style.css'
import {tour,tokens} from './lesson'
import {Heads} from './Heads'
const recent=['qwen4-35b-a3b','deepseek-v41-flash','glm-54','kimi-k3','minimax-m3','mimo-v25']

async function get<T>(path:string,signal:AbortSignal):Promise<T>{
  const response=await fetch('/api/models'+path,{signal})
  if(!response.ok)throw Error()
  return response.json()
}

function Scene({model,lesson,autostart}:{model:Model,lesson:()=>void,autostart:boolean}){
  const [index,jump]=useState(autostart?0:-1)
  const [playing,play]=useState(autostart)
  const [heads,showHeads]=useState<false|'GQA'|'MoE'>(false)
  const step=tour[index]
  const inspect=(type:'GQA'|'MoE')=>{play(false);showHeads(type)}
  function explore(i:number){play(false);jump(-1);showHeads(false);set(i)}
  function go(i:number,auto=false){
    showHeads(false)
    play(auto && i<tour.length-1)
    jump(i)
    set(i>0 && i<8?0:-1)
  }
  useEffect(()=>{
    if(!playing)return
    const timer=setTimeout(()=>go(index+1,true),6500)
    return ()=>clearTimeout(timer)
  },[playing,index])

  const [layer,set]=useState(-1)
  const [error,fail]=useState(false)
  const host=useRef<HTMLDivElement>(null)
  const view=useRef<ReturnType<typeof mount>|null>(null)
  const c=model.config,n=c.num_hidden_layers
  const {attention,note,ffn,feed}=describe(c,Math.max(0,layer))
  useEffect(()=>{
    try{
      const scene=mount(host.current!,c,layer,explore,inspect,()=>play(false))
      view.current=scene
      return scene.destroy
    }catch(e){console.error(e);fail(true)}
  },[c,layer])
  useEffect(()=>{view.current?.focus(step?.[0]??'')},[index,layer])
  const variants=Array.from(new Set(c.schedule))
  const intro=c.loop_layers?String(c.loop_prelude_layers)+' 层前段 → '+c.loop_layers+' 层循环 '+c.loop_cycles+' 次 → '+(n-c.loop_layers-c.loop_prelude_layers!)+' 层尾段。按物理层编号。':
    c.encoder_layers?'前 '+c.encoder_layers+' 层为因果编码器，后 '+(n-c.encoder_layers)+' 层为解码器。':
    c.hc_count?'每四层有三层 Gated DeltaNet 和一层 QSA。四路残差合并示意。点击紫色专家阵列所在层，再点阵列查看路由。':
    c.model_type==='kimi_linear'?'蓝色为 Gated MLA，其余为 KDA。AttnRes 仅标出合并位置。':''
  return <main className={step?"tour":""}>
    <aside>
      <small>01 / ARCHITECTURE</small>
      <h1>{model.name}</h1>
      <p>文本主干 · 结构示意</p>
      <div className="metrics">{[[n,'层数'],[c.hidden_size,'隐藏维度'],[c.num_attention_heads,c.linear_num_value_heads?'完整/稀疏头':'注意力头']].map(([v,k])=><div key={k}><b>{v}</b>{k}</div>)}</div>
      {model.id==='qwen3-8b'?step?<div className="lesson">
        <div className="row"><small>教学示意 · {index+1} / {tour.length}</small><button onClick={()=>explore(-1)}>退出</button></div>
        <div className="tokens">{tokens.map(t=><span key={t}>{t}</span>)}{index===tour.length-1 && <span>！</span>}</div>
        <select aria-label="教学步骤" value={index} onChange={e=>go(+e.target.value)}>{tour.map((t,i)=><option key={i} value={i}>{t[1]}</option>)}</select>
        <p aria-live="polite">{step[2]}</p>
        <div className="row">
          <button disabled={!index} onClick={()=>go(index-1)}>上一步</button>
          <button onClick={()=>playing?play(false):go(index===tour.length-1?0:index,true)}>{playing?'暂停':index===tour.length-1?'重播':'播放'}</button>
          <button disabled={index===tour.length-1} onClick={()=>go(index+1)}>下一步</button>
        </div>
      </div>:<button className="primary" onClick={()=>go(0,true)}>▶　跟踪一个 Token · 12 步</button>:
        <button className="primary" onClick={lesson}>进入 Qwen3-8B 教学 →</button>}
      <div className="row"><h2>{layer<0?'结构总览':'第 '+(layer+1)+' 层'}</h2>
        <button onClick={()=>explore(layer<0?0:-1)}>{layer<0?'展开第一层 ↗':'返回总览 ↙'}</button></div>
      <p>{layer<0?'沿箭头从下往上读，每层先看左侧注意力，再看右侧前馈网络。悬停查看模块，点击展开该层。':'从下往上读。右侧紫色箭头表示残差旁路，＋ 表示合并。'}</p>
      {intro && <p>{intro}</p>}
      {variants.length>1 && <div className="variants">{variants.map((t,i)=><button key={t} onClick={()=>explore(c.schedule!.indexOf(t))}><i className={i?'blue':''}/>{t} ↗</button>)}</div>}
      {attention==='GQA' && layer>=0 && <button className="primary" onClick={()=>inspect('GQA')}>展开 Q / K / V 分组 ↗</button>}
      {layer>=0 && ffn==='MoE' && <button className="primary" onClick={()=>inspect('MoE')}>查看专家路由 ↗</button>}
      <label>跳转到层 <select value={layer} onChange={e=>explore(+e.target.value)}>
        <option value={-1}>全部 {n} 层</option>
        {Array.from({length:n},(_,i)=><option key={i} value={i}>Layer {i+1}</option>)}
      </select></label>
      <h3><i/>{layer<0?'首层 · ':''}{attention} 注意力</h3><p>{note}</p>
      <h3><i className={ffn==='MoE'?'violet':'amber'}/>{ffn} 前馈网络</h3><p>{feed}</p>
      {layer<0 && !!c.first_k_dense_replace && <p>从第 {c.first_k_dense_replace+1} 层切换为 MoE 专家网络。</p>}
      <a href={model.source.url} target="_blank" rel="noreferrer">查看参数来源 ↗</a>
    </aside>
    <section>
      <div ref={host} className="stage" />
      <div className="tools"><small>{layer<0?'OVERVIEW':'LAYER '+(layer+1)+' / '+n}</small>{layer>=0 && <button onClick={()=>explore(-1)}>← 总览</button>}<button onClick={()=>{play(false);view.current?.reset()}}>↺ 复位视角</button></div>
      {error && <div className="error">三维渲染失败，请检查 WebGL 2 支持后刷新。</div>}
      {heads==='MoE' && <Experts c={c} close={()=>showHeads(false)}/>}
      {heads==='GQA' && <Heads c={c} close={()=>showHeads(false)}/>}
      <footer>拖动旋转　·　滚轮缩放　·　右键平移<br/>
      {variants.length?variants.map((t,i)=><span key={t}><i className={i?'blue':''}/>{t}　</span>):<><i/>注意力　</>}{(c.compress_ratios || c.full_attention_interval) && <><i className="blue"/>{c.compress_ratios?'128 倍压缩':'线性注意力'}　</>}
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
      :model?<Scene key={model.id} model={model} autostart={auto && model.id==='qwen3-8b'} lesson={()=>{startLesson(true);choose('qwen3-8b')}}/>:<div className="error">正在载入模型…</div>}
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)
