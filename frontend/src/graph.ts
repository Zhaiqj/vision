import {describe,type Model} from './model.ts'
import {bands,route} from './architecture.ts'
import {tour} from './lesson.ts'
import {steps,type Demo,type Mechanism} from './attention.ts'
import type {Target,TraceKey} from './trace.ts'

export type Point=[number,number,number]
export type Inspect='GQA'|'MoE'|Mechanism
export type Part={name:string,note:string,layer:number,inspect?:Inspect}
export type Cell={pos:Point,size:Point,color:string,part:Part,info?:string,target?:Target}
export type Link={points:Point[],color:string,arrow:boolean,thin:boolean}
export type Stage={part:Part,paths:Link[],duration:number,caption:string}
export type Tag={pos:Point,text:string,style:string,key?:TraceKey}
export const colors={state:'#26deb9',attn:'#50b6ff',expert:'#a181ff',dense:'#ffa85d',io:'#7e99be',skip:'#ea95e1',route:'#ffcf68'}
const {state,attn,expert,dense,io,skip}=colors
const main='#80deed'
export function build(c:Model['config'],layer:number,token:number,tutorial=false,demo?:Demo){
  const cells:Cell[]=[],links:Link[]=[],tags:Tag[]=[],stages:Stage[]=[]
  const offsets=new Map<Stage,[number,number]>()
  const n=c.num_hidden_layers
  const group=(name:string,note:string,i=-1,inspect?:Inspect):Part=>({name,note,layer:i,inspect})
  function box(part:Part,pos:Point,size:Point,color:string,info?:string,target?:Target){cells.push({part,pos,size,color,info,target})}
  function tag(text:string,pos:Point,style=''){tags.push({text,pos,style})}
  function wire(points:Point[],color=main,arrow=false,thin=false){
    const link={points,color,arrow,thin}
    links.push(link)
    return link
  }
  let last:Point=[0,-6.25,1.15]
  function travel(part:Part,end:Point,via:Point[]=[],duration=2.5,caption=part.name){
    const path=wire([last,...via,end],main,true)
    const stage={part,paths:[path],duration,caption}
    stages.push(stage)
    last=end
    return stage
  }
  function plate(name:string,note:string,y:number,width:number,color=io){
    const p=group(name,note)
    box(p,[0,y,0],[width,.21,1.45],color)
    tag(name,[-width/2-1.2,y,0])
    return travel(p,[0,y,.94])
  }
  function attention(i:number,x:number,y:number,detail=false){
    const {attention:a,note}=describe(c,i)
    const p=group(a,note,i,a==='GQA'||a==='QSA'||a==='DeltaNet'?a:undefined)
    const w=detail?5:3.72
    if(['DeltaNet','KDA','Linear'].includes(a)){
      // Recurrent state, update gate and a local feedback loop.
      for(let j=0;j<3;j++)box(p,[x-.46,y+(j-1)*.23,0],[w*.66,.16,1.76],state)
      for(let j=0;j<4;j++)box(p,[x+w*.34,y,(j-1.5)*.46],[.73,.7,.27],'#54f5cf')
      wire([[x-1.1,y+.32,0],[x-w*.59,y+.54,0],[x-w*.59,y-.54,0],[x-1.1,y-.32,0]],state,true)
    }else if(a==='GQA'||a==='MHA'){
      const groups=a==='GQA'?c.num_key_value_heads:Math.min(c.num_attention_heads,12)
      const per=a==='GQA'?c.num_attention_heads/groups:1
      for(let g=0;g<groups;g++){
        const span=w/groups,mid=x-w/2+(g+.5)*span
        box(p,[mid,y-.27,0],[span*.86,.22,1.5],attn)
        for(let j=0;j<per;j++)box(p,[mid+((j+.5)/per-.5)*span,y+.16,0],[span*.74/per,.43,1.68],state)
      }
    }else if(a.includes('MLA')||a.includes('×')||a==='DSA'){
      const ratio=c.compress_ratios?.[i]
      for(const s of [-1,1])box(p,[x,y+s*.39,0],[w,.14,1.6],attn)
      box(p,[x,y,0],[w*(ratio===128?.18:.43),.48,1.48],state)
      for(const s of [-1,1])wire([[x+s*w*.45,y-.3,.8],[x+s*w*.14,y,.8],[x+s*w*.45,y+.3,.8]],attn,false,true)
    }else if(a==='SWA'||a==='Window'||a==='Global'){
      for(let j=0;j<9;j++)box(p,[x+(j-4)*w/9,y,0],[w/11,.43,1.52],a==='Global'||j>=5?attn:'#364a6a')
      box(p,[x+(a==='Global'?0:w*.28),y+.34,0],[w*(a==='Global'?1:.45),.12,1.62],state)
    }else{
      // Index strip with a small sample of positions.
      box(p,[x,y-.29,0],[w,.19,1.7],io)
      for(let j=0;j<10;j++){
        const on=[0,3,4,8].includes(j)
        box(p,[x+(j-4.5)*w/10,y+.14,0],[w*.085,on?.58:.24,1.54],on?attn:'#314966')
      }
      if(a==='Shared index')box(p,[x,y+.51,0],[w*.7,.1,.8],state)
    }
    return p
  }
  function feed(i:number,x:number,y:number,detail=false){
    const {moe,ffn,feed}=describe(c,i)
    const p=group(ffn,feed+(moe?' 路由为教学示意。':''),i,moe?'MoE':undefined)
    const w=detail?5.6:3.9
    const branches:Point[]=[]
    if(!moe){
      for(let j=-1;j<=1;j++)box(p,[x,y+j*.3,0],[w*(j?.69:1),.19,1.65],dense)
    }else{
      const count=c.n_routed_experts!,k=c.num_experts_per_tok!
      const cols=detail?32:Math.min(12,Math.ceil(Math.sqrt(count)/2))
      const rows=detail?Math.ceil(count/cols):3
      const live=new Set(route(count,k,token).map(j=>Math.floor(j*cols*rows/count)))
      for(let j=0;j<cols*rows;j++){
        const active=live.has(j)
        const cx=x+((j%cols+.5)/cols-.5)*w,cz=((Math.floor(j/cols)+.5)/rows-.5)*1.94
        box(p,[cx,y+(active?.11:0),cz],[w*.8/cols,active?.75:.52,1.55/rows],active?'#d6bcff':expert)
        if(active)branches.push([cx,y+.54,cz])
      }
      if(c.n_shared_experts){
        for(let j=0;j<c.n_shared_experts;j++)box(p,[x,y-.47-j*.17,0],[w,.11,1.98],dense)
      }
    }
    return {p,branches}
  }
  function distribute(stage:Stage,points:Point[]){
    const rail=stage.paths[0].points
    for(const p of points)stage.paths.push(wire([rail[0],p,rail[rail.length-1]],expert,false,true))
  }
  // One continuous bypass can span multiple main-path steps.
  function span(bypass:Link,steps:Stage[]){
    const total=steps.reduce((sum,s)=>sum+s.duration,0)
    let elapsed=0
    for(const s of steps){
      offsets.set(s,[elapsed/total,s.duration/total])
      s.paths.push(bypass)
      elapsed+=s.duration
    }
  }
  if(demo){
    const y=[-5,-2.5,0,2.5,5]
    const story=steps(demo)
    const parts=story.map(([name,,note])=>group(name,note,layer))
    const ports:Point[]=y.map(h=>[0,h,1.65])
    const delta=demo.kind==='DeltaNet'
    parts.forEach((p,j)=>{
      travel(p,ports[j],[],4.8,p.name)
      tag(p.name,[delta?-3.84:-5.05,y[j],0],'attn')
    })
    const tiles=(j:number,matrix:number[][])=>{
      matrix.forEach((row,r)=>row.forEach((v,col)=>{
        const h=.12+Math.min(1,Math.abs(v))*.94
        const z=(r-(matrix.length-1)/2)*.63
        const address=matrix.length===1?'分量 '+(col+1):'第 '+(r+1)+' 行，第 '+(col+1)+' 列'
        box(parts[j],[(col-1.5)*1.05,y[j]+h/2-.24,z],[.97,h,.55],Math.abs(v)<.005?'#40516e':v>0?state:expert,
          address+'  ·  '+v.toFixed(4),j===3?{row:r,col}:j===4?{col}:undefined)
      }))
    }
    if(demo.kind==='DeltaNet'){
      tiles(0,demo.prev)
      tiles(1,demo.faded)
      tiles(2,[demo.delta])
      tiles(3,demo.next)
      tag('α × '+demo.retention,[3.48,y[1],0],'pink')
      tag('β × '+demo.beta,[3.48,y[2],0],'pink')
      const carry=wire([ports[1],[2.84,-2.5,1.65],[2.84,2.5,1.65],ports[3]],skip,true)
      span(carry,stages.slice(2,4))
    }else{
      const peak=Math.max(.01,...demo.groups.map(g=>g.score??0))
      demo.groups.forEach(({g,tail,keep,positions,score})=>{
        const x=(g-2)*1.55
        const tint=tail?colors.route:keep?state:'#455675'
        const h=.13+(score??0)/peak*1.27
        const point=(j:number):Point=>[x,y[j],.86]
        const groupInfo='第 '+(g+1)+' 组  ·  位置 '+(positions[0]+1)+'–'+(positions.at(-1)!+1)
        positions.forEach((p,k)=>{
          const cx=x+((k+.5)/demo.size-.5)*1.34
          const weight=demo.weights[demo.visible.indexOf(p)]
          box(parts[0],[cx,y[0],0],[1.13/demo.size,.44,1.6],tail?colors.route:attn,'位置 '+(p+1)+'  ·  第 '+(g+1)+' 组')
          box(parts[3],[cx,y[3],0],[1.13/demo.size,keep?.62:.14,1.6],tint,
            '位置 '+(p+1)+'  ·  '+(keep?'权重 '+(weight*100).toFixed(2)+'%':'跳过'))
        })
        if(!tail){
          box(parts[1],[x,y[1],0],[1.31,.45,1.3],attn,groupInfo)
          box(parts[2],[x,y[2]+h/2-.45,0],[1.23,h,1.3],keep?state:io,groupInfo+'\n索引分数 '+score!.toFixed(4))
          for(const j of [1,2,3]){
            stages[j].paths.push(wire([point(j-1),point(j)],j===3?tint:attn,false,true))
          }
        }else{
          const direct=wire([point(0),[4.1,-4.45,.9],[4.1,2,.9],point(3)],colors.route,true)
          span(direct,stages.slice(1,4))
        }
        if(keep)stages[4].paths.push(wire([point(3),[x,3.54,1],ports[4]],tint,true,true))
      })
      tag(demo.visible.length+' / '+demo.count,[5,y[3],0],'attn')
    }
    tiles(4,[demo.output])
    return {cells,links,tags,stages,offsets}
  }
  const norm=c.model_type==='gpt3'?'LayerNorm':'RMSNorm'
  if(layer<0 && !tutorial && c.encoder_layers){
    // Stage-local depth runs bottom to top on both sides. Only the last
    // encoder state feeds the global cache. Show it separately from the main path.
    last=[-3.42,-6.25,1.15]
    const embedding=group('Embedding','输入先由因果编码器读取。')
    box(embedding,[-3.42,-5.44,0],[4.25,.28,1.6],io)
    tag('Embedding',[-6.53,-5.44,0])
    travel(embedding,[-3.42,-5.44,1.2])
    const e=c.encoder_layers
    const kv:Point=[-3.42,4.48,1.2]
    const cache=group('全局 KV','编码器末端的状态投影成全局 KV，供解码器使用。')
    box(cache,[0,0,0],[.8,5.88,1.16],state)
    tag('全局 KV',[0,0,1.15],'pink')
    const writeKV=wire([kv,[-.05,4.48,1.2],[-.05,2.95,.58]],skip,true)
    const towers=bands(c)
    for(const side of [0,1]){
      const x=side?3.42:-3.42
      tag(side?'解码器 · '+(n-e)+' 层':'因果编码器 · '+e+' 层',[x,5.91,0],'attn')
      for(let j=0;j<2;j++){
        const {start:i,end}=towers[2*side+j], y=-3.84+j*4.68
        const a=attention(i,x,y),f=feed(i,x,y+2.17)
        const range='L'+(i+1)+'–'+end
        tag(range,[x+(side?3.14:-3.14),y+1,0])
        const entry:Point=[x,y,1.2]
        const via:Point[]=side && !j?[[-1.24,4.48,1.2],[-1.24,-5.18,1.2],[x,-5.18,1.2]]:[]
        const layerStage=travel(a,entry,via,via.length?4:2.5,range+' · '+a.name)
        if(side){
          if(!j)layerStage.paths.push(writeKV)
          layerStage.paths.push(wire([[.4,y+1.35,.58],[1.16,y+1.35,1.2],entry],skip,true))
        }
        distribute(travel(f.p,[x,y+2.17,1.2],[],2.6,range+' · MoE'),f.branches)
      }
      if(!side)travel(cache,kv)
      else{
        const output=group('输出投影','最终归一化后，投影到词表。')
        box(output,[x,4.7,0],[4.1,.25,1.6],attn)
        tag('LM Head',[x+2.94,4.7,0])
        travel(output,[x,4.7,1.2])
      }
    }
  }else if(layer<0 && !tutorial){
    const rows=bands(c)
    const pitch=rows.length===5?2.03:rows.length===4?2.52:3.25
    const bottom=-(rows.length-1)*pitch/2
    plate('Embedding','将当前输入位置映射为 '+c.hidden_size+' 维向量。',-5.78,5.1)
    rows.forEach((b,g)=>{
      const i=b.start,y=bottom+g*pitch
      const x=0
      const left=x-2.66,right=x+2.66
      const a=attention(i,left,y),f=feed(i,right,y)
      const range='L'+(i+1)+(b.end>i+1?'–'+b.end:'')
      const multi=b.end-i>1
      const title=multi?range+' · '+b.name:range+' · '+a.name
      tag(title,[left-3.7,y,.3],'attn')
      tag(f.p.name==='MoE'?'MoE · '+c.num_experts_per_tok+'/'+c.n_routed_experts:'FFN',[right+3.74,y,0],'feed')
      const entry:Point=[left,y,1.12],exit:Point=[right,y,1.12]
      const mid=(y+last[1])/2
      travel(a,entry,[[last[0],mid,1.2],[left,mid,1.2]],2.7,title)
      const transfer=travel(f.p,exit,[[x-.45,y,1.12],[x+.45,y,1.12]],2.35,range+' · '+f.p.name)
      distribute(transfer,f.branches)
      if(c.model_type==='kimi_linear' && g>0){
        const prev=y-pitch
        const bank=group('AttnRes','当前子层可以从先前的表示中聚合信息。连线仅示意跨层读取。',i)
        box(bank,[-5.32,prev+.94,.2],[.78,.2,1.18],skip)
        wire([[-5.32,prev+.94,.2],[-4.95,y,1.12],entry],skip,true)
      }
      if(b.repeat){
        const loop=wire([exit,[5.46,y,1.12],[5.46,y+.99,1.12],[left,y+.99,1.12],entry],skip,true)
        tag('↻ ×'+b.repeat,[5.73,y+.99,1.12],'pink')
        for(let j=1;j<b.repeat;j++){
          stages.push({part:a,paths:[loop],duration:3,caption:'循环返回 · 第 '+(j+1)+' 轮'}, {...transfer,caption:range+' · 再次执行'})
        }
      }
    })
    if(c.hc_count || c.full_attention_interval){
      const folded=group('后续周期','其余 '+(n/4-1)+' 个周期压缩显示，层间参数独立。可用层分布逐层展开。')
      for(let k=0;k<3;k++)box(folded,[5.32,4.43+.18*k,0],[1.36,.09,1.24],state)
      tag('× '+(n/4-1),[6.92,4.68,0],'pink')
      travel(folded,[5.32,4.63,.9],[[4.2,3.78,1.12]],1.85)
    }
    const top=group(norm,'最后的归一化。')
    box(top,[0,5.25,0],[4.4,.16,1.5],io)
    tag(norm,[-3.52,5.25,0])
    travel(top,[0,5.25,.95],[[last[0],4.85,1.15],[0,4.85,1.15]],1.85)
    if(c.hc_count){
      for(let j=0;j<c.hc_count;j++){
        const x=-5.7-j*.18
        const bypass=wire([[-2.48,-5.78,0],[x,-5.3,0],[x,4.8,0],[-2.2,5.15,0]],skip,false,true)
        span(bypass,stages.slice(1))
      }
      tag('×'+c.hc_count+' 残差流',[-6.5,0,0],'pink')
    }
    plate('LM Head','将最后位置的隐藏状态投影到词表。',6.14,5.05,attn)
  }else{
    const i=tutorial?0:layer
    if(tutorial)plate('Embedding',tour[0][2],-5.85,3.8)
    const step=tutorial?.97:1.47,base=tutorial?-4.75:-5.24
    const y=(k:number)=>base+k*step
    const line=(k:number,name:string,note:string,color=io,width=3.45)=>{
      const p=group(name,note,i)
      box(p,[0,y(k),0],[width,.18,1.14],color)
      tag(name,[-4.15,y(k),0])
      return travel(p,[0,y(k),1.23])
    }
    line(0,'输入','输入宽度为 '+c.hidden_size+'。')
    line(1,norm,'注意力前归一化。')
    const a=attention(i,0,y(2),true)
    travel(a,[0,y(2),1.23])
    tag(a.name,[-4.15,y(2),0],'attn')
    function merge(k:number){
      const p=group('残差相加',k===3?'合并原始输入和注意力输出。':'合并前馈输出与第一条残差的结果。',i)
      box(p,[0,y(k),0],[.6,.38,.6],skip)
      tag('＋ 残差',[-4.15,y(k),0],'pink')
      travel(p,[0,y(k),1.23])
      const type=c.hc_count?'混合 ×'+c.hc_count:c.model_type==='kimi_linear'?'AttnRes':'残差'
      for(let j=0;j<(c.hc_count??1);j++){
        const x=3.52+j*.25
        const bypass=wire([[0,y(k-3),1.23],[x,y(k-3)+.24,1.23],[x,y(k)-.27,1.23],[0,y(k),1.23]],skip,true)
        span(bypass,stages.slice(-3))
      }
      tag(type,[4.62,y(k-1.5),1.23],'pink')
    }
    merge(3)
    line(4,norm,'前馈网络前归一化。')
    const f=feed(i,0,y(5),true)
    tag(f.p.name,[-4.15,y(5),0],'feed')
    distribute(travel(f.p,[0,y(5),1.23]),f.branches)
    merge(6)
    if(!tutorial)line(7,'输出','传递到下一层或输出端。')
    if(tutorial){
      const rest=group('L2–36',tour[8][2])
      for(let j=0;j<5;j++)box(rest,[0,3.12+j*.14,0],[3.9,.09,1.3],state)
      tag(rest.name,[-4.15,3.43,0])
      travel(rest,[0,3.52,1.23])
      plate(norm,tour[9][2],4.52,3.8)
      plate('LM Head',tour[10][2],5.4,4.1,attn)
      tag('采样',[0,6.15,1.23])
      travel(group('采样',tour[11][2]),[0,6.15,1.23])
      stages.forEach((s,j)=>{s.caption=tour[j][1];s.part.note=tour[j][2];s.duration=5.5})
    }
  }
  return {cells,links,tags,stages,offsets}
}
