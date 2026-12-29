import {useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {describe,type Model} from './model'
import {mount} from './scene'
import './style.css'

async function get<T>(path:string,signal:AbortSignal):Promise<T>{
  const response=await fetch('/api/models'+path,{signal})
  if(!response.ok)throw Error()
  return response.json()
}

function Scene({model}:{model:Model}){
  const [layer,set]=useState(-1)
  const [error,fail]=useState(false)
  const host=useRef<HTMLDivElement>(null)
  const view=useRef<ReturnType<typeof mount>|null>(null)
  const c=model.config,n=c.num_hidden_layers
  const {attention,note,ffn,feed}=describe(c,Math.max(0,layer))
  useEffect(()=>{
    try{
      const scene=mount(host.current!,c,layer,set)
      view.current=scene
      return scene.destroy
    }catch(e){console.error(e);fail(true)}
  },[c,layer])
  return <main>
    <aside>
      <small>01 / ARCHITECTURE</small>
      <h1>{model.name}</h1>
      <p>文本主干 · 结构示意</p>
      <div className="metrics">{[[n,'层数'],[c.hidden_size,'隐藏维度'],[c.num_attention_heads,'注意力头']].map(([v,k])=><div key={k}><b>{v}</b>{k}</div>)}</div>
      <div className="row"><h2>{layer<0?'结构总览':'第 '+(layer+1)+' 层'}</h2>
        <button onClick={()=>set(layer<0?0:-1)}>{layer<0?'展开第一层 ↗':'返回总览 ↙'}</button></div>
      <p>{layer<0?'从下方的词嵌入出发，沿层堆栈向上读到输出。点击任一层查看内部结构。':'从下往上读。右侧折线表示残差旁路，＋ 表示合并。'}</p>
      <label>跳转到层 <select value={layer} onChange={e=>set(+e.target.value)}>
        <option value={-1}>全部 {n} 层</option>
        {Array.from({length:n},(_,i)=><option key={i} value={i}>Layer {i+1}</option>)}
      </select></label>
      <h3><i/>{layer<0?'首层 · ':''}{attention} 注意力</h3><p>{note}</p>
      <h3><i className={ffn==='MoE'?'violet':'amber'}/>{ffn} 前馈网络</h3><p>{feed}</p>
      {layer<0 && c.first_k_dense_replace && <p>从第 {c.first_k_dense_replace+1} 层切换为 MoE 专家网络。</p>}
      <a href={model.source.url} target="_blank" rel="noreferrer">查看参数来源 ↗</a>
    </aside>
    <section>
      <div ref={host} className="stage" />
      <div className="tools"><small>{layer<0?'OVERVIEW':'LAYER '+(layer+1)+' / '+n}</small><button onClick={()=>view.current?.reset()}>↺ 复位视角</button></div>
      {error && <div className="error">三维渲染失败，请检查 WebGL 2 支持后刷新。</div>}
      <footer>拖动旋转　·　滚轮缩放　·　右键平移<br/>
      <i/>注意力　{(c.compress_ratios || c.full_attention_interval) && <><i className="blue"/>{c.compress_ratios?'128 倍压缩':'线性注意力'}　</>}
      <i className="amber"/>稠密投影{c.n_routed_experts && <>　<i className="violet"/>专家阵列</>}</footer>
    </section>
  </main>
}

function App(){
  const [list,options]=useState<Pick<Model,'id'|'name'>[]>([])
  const [id,choose]=useState('qwen3-8b')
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
      <select aria-label="切换模型" value={model?.id??id} onChange={e=>choose(e.target.value)}>
        {list.map(x=><option key={x.id} value={x.id}>{x.name}</option>)}</select>
      <a href="https://github.com/Zhaiqj/vision">GitHub ↗</a>
    </header>
    {error?<div className="error">无法读取模型，请检查后端服务。 <button onClick={()=>attempt(retry+1)}>重试</button></div>
      :model?<Scene key={model.id} model={model}/>:<div className="error">正在载入模型…</div>}
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)
