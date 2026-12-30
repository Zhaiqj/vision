import {Fragment} from 'react'
import type {Model} from './model'

export function Flow({c, target, index, total, layer, onStack}:{c:Model['config']; target:string; index:number; total:number; layer:number; onStack:()=>void}){
  const norm = c.model_type==='gpt3'?'LayerNorm':'RMSNorm'
  const inStack = ['input','norm1','attention','add1','norm2','ffn','add2','rest'].includes(target)
  const nodes = [
    {id:'token', label:'输入 Token', sub:'「好」', on:target==='embed'},
    {id:'embed', label:'词嵌入', sub:String(c.hidden_size), on:target==='embed'},
    {id:'stack', label:layer>=0?'第 '+(layer+1)+' 层':c.num_hidden_layers+' 层', sub:layer>=0?'展开中':'点击展开', on:inStack||(!target&&layer>=0), onClick:onStack},
    {id:'norm', label:'归一化', sub:norm, on:target==='norm1'||target==='norm2'||target==='final'},
    {id:'res', label:'残差相加', sub:'× 2', on:target==='add1'||target==='add2'},
    {id:'head', label:'LM Head', sub:c.vocab_size?String(c.vocab_size):'—', on:target==='head'},
    {id:'sample', label:'采样', sub:'softmax', on:target==='head'&&index===total-1},
  ]
  return <div className="flow" role="group" aria-label="Token 流转路径">
    {nodes.map((n,i)=><Fragment key={n.id}>
      {i>0 && <span className="link" aria-hidden="true"/>}
      <button className={'node'+(n.on?' on':'')} data-click={n.onClick?1:0}
        aria-current={n.on?'step':undefined} onClick={n.onClick}>
        <b>{n.label}</b><span>{n.sub}</span>
      </button>
    </Fragment>)}
  </div>
}
