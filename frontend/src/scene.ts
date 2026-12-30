import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {describe, type Model} from './model'

export function mount(host: HTMLElement, c: Model['config'], selected: number, select: (i:number)=>void, inspect:(type:'GQA'|'MoE')=>void, pause:()=>void) {
  const renderer = new T.WebGLRenderer({alpha:true,antialias:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  const canvas = renderer.domElement
  host.append(canvas)
  const scene = new T.Scene()
  const camera = new T.OrthographicCamera(-1,1,1,-1,.1,200)
  camera.position.set(5,2.6,22)
  const controls = new OrbitControls(camera,canvas)
  controls.minZoom = .35
  controls.maxZoom = 14
  controls.zoomToCursor = true
  const sun = new T.DirectionalLight(0xffffff,2.25)
  sun.position.set(-4,10,6)
  scene.add(sun,new T.AmbientLight(0xffffff,1.55))
  const labels: [HTMLSpanElement,T.Vector3][] = []
  function label(text:string,x:number,y:number,z=0) {
    const el = document.createElement('span')
    el.textContent = text
    el.className = 'tag'
    host.append(el)
    labels.push([el,new T.Vector3(x,y,z)])
  }
  const geometry = new T.BoxGeometry()
  const material = new T.MeshLambertMaterial()
  let title='', detail='', target=''
  function part(name:string, info:string){ title=name;detail=info }
  const boxes: {matrix:T.Matrix4,color:string,id:number,target:string,title:string,detail:string}[] = []
  function box(x:number,y:number,z:number,w:number,h:number,d:number,color:string,id=-1){
    boxes.push({matrix:new T.Matrix4().makeScale(w,h,d).setPosition(x,y,z),color,id,target,title,detail})
  }
  const teal='#41b7a0', blue='#6496df', sand='#eda75e', plum='#ac8ddd', ink='#345164'
  const n=c.num_hidden_layers

  const norm=c.model_type==='gpt3'?'LayerNorm':'RMSNorm'
  const arrows:T.ArrowHelper[]=[]
  function arrow(x:number,a:number,b:number,dx=0,color='#246f69'){
    const dir=new T.Vector3(dx,b-a,0)
    const length=dir.length()
    const flow=new T.ArrowHelper(dir.normalize(),new T.Vector3(x,a,0),length,color,Math.min(.23,length*.55),.21)
    arrows.push(flow)
    scene.add(flow)
  }
  if(selected < 0){
    // Divide the stack for readability only. Every layer remains pickable.
    const cuts=c.loop_layers?[0,c.loop_prelude_layers!,c.loop_prelude_layers!+c.loop_layers,n]:[0,Math.floor(n/4),Math.floor(n/2),Math.floor(3*n/4),n]
    const groups=cuts.length-1,pitch=9.52/groups,height=pitch-.66
    const secondary=c.schedule?.find(t=>t!==c.schedule![0])
    for(let g=0;g<groups;g++){
      const first=cuts[g],end=cuts[g+1]
      const base=-4.62+g*pitch,step=height/(end-first)
      label('L'+(first+1)+' – '+end,-4.45,base+height/2)
      if(c.encoder_layers)label(first<c.encoder_layers?'编码':'解码',4.35,base+height/2)
      if(c.loop_layers)label(['前段','循环 ×'+c.loop_cycles,'尾段'][g],4.5,base+height/2)
      if(g)arrow(0,base-.56,base-.09)
      for(let i=first;i<end;i++){
        target=i===0?"first":"rest"
        const y=base+(i-first+.5)*step
        const {moe,attention,ffn,note,feed}=describe(c,i)
        const color=attention===secondary||attention==='Linear'||attention.includes('128')?blue:teal
        part(attention+' 注意力',note)
        box(-1.86,y,0,3.05,step*.73,1.45,color,i)
        part(ffn+' 前馈网络',feed)
        if(moe){
          for(let j=0;j<6;j++)box(.59+j*.51,y,0,.44,step*.73,1.45,plum,i)
        }else box(1.86,y,0,3.05,step*.73,1.45,sand,i)
      }
    }
    label('注意力',-1.86,-5.03)
    label('前馈网络',1.86,-5.03)
    for(const [y,name,info] of [[-5.95,'词嵌入','将 Token ID 映射成 '+c.hidden_size+' 维向量。'],[5.1,norm,'输出投影前的最终归一化。'],[6.05,'LM Head','将隐藏状态投影为词表中各个 Token 的分数。']] as const){
      target=y<0?"embed":y<6?"final":"head"
      part(name,info)
      box(0,y,0,6.75,.22,1.45,ink)
      label(name,-4.55,y)
    }
    arrow(0,-5.8,-4.75)
    arrow(0,4.35,4.9)
    arrow(0,5.28,5.86)
  }else{
    const {moe,attention,ffn,note,feed}=describe(c,selected)
    const steps=[
      [-5.9,'输入','接收 '+c.hidden_size+' 维隐藏状态。',.1],
      [-4.6,norm,'注意力计算前的归一化。',.1],
      [-2.95,attention,note,.44],
      [-1.22,'残差相加','把输入与注意力输出相加。',.24],
      [.3,norm,'前馈计算前的归一化。',.1],
      [2.2,ffn,feed,.52],
      [4.1,'残差相加','把第一次相加的结果与前馈输出相加。',.24],
      [5.8,'输出','传给下一层或最终归一化。',.1]
    ] as const
    steps.forEach(([y,name,info,r],i)=>{
      target=['input','norm1','attention','add1','norm2','ffn','add2','output'][i]
      part(name,info)
      label(name,-4.16,y)
      if(i)arrow(0,steps[i-1][0]+steps[i-1][3],y-r-.06)
      if(name==='残差相加'){
        box(0,y,0,.56,.48,.48,ink)
        label('＋',0,y,.26)
      }
      else if(name===attention){
        const count=attention==='Linear'||attention==='DeltaNet'?c.linear_num_value_heads!:c.num_attention_heads
        const color=attention==='Linear'||attention.includes('128')||c.schedule && attention!==c.schedule[0]?blue:teal
        for(let j=0;j<count;j++)box((j+.5-count/2)*5/count,y,0,4.4/count,.84,1.8,color)
      }else if(name===ffn && moe){
        const count=c.n_routed_experts!
        const cols=32,rows=Math.ceil(count/cols),depth=1.85/rows
        for(let j=0;j<count;j++) box((j%cols-15.5)*.155,y,(Math.floor(j/cols)+.5-rows/2)*depth,.13,.66,depth*.78,plum)
        if(c.n_shared_experts)box(0,y,1.1,4.96,.66,.21,sand)
      }else if(name===ffn){
        for(let j=-1;j<=1;j++)box(0,y+j*.34,0,j?4:5.4,.23,1.8,sand)
      }else box(0,y,0,4,.15,1.45,ink)
    })
    for(const [a,b] of [[-5.9,-1.22],[-1.22,4.1]]){
      const bypass='#9759bc'
      const startX=a===-5.9?2:0, startY=a===-5.9?a:a+.45
      arrow(startX,startY,startY,3.65-startX,bypass)
      arrow(3.65,startY,b,0,bypass)
      arrow(3.65,b,b,-3.3,bypass)
      label(c.hc_count?'混合 ×'+c.hc_count:c.model_type==='kimi_linear'?'AttnRes':'残差',3.65,(a+b)/2)
    }
  }
  const mesh=new T.InstancedMesh(geometry,material,boxes.length)
  boxes.forEach(({matrix,color},i)=>{mesh.setMatrixAt(i,matrix);mesh.setColorAt(i,new T.Color(color))})
  scene.add(mesh)
  function render(){
    renderer.render(scene,camera)
    for(const [el,pos] of labels){
      const p=pos.clone().project(camera)
      el.style.left=(p.x+1)*50+'%'
      el.style.top=(1-p.y)*50+'%'
    }
  }
  function resize(){
    const w=host.clientWidth,h=host.clientHeight
    if(!w || !h)return
    const v=Math.max(7.05,5.85*h/w)
    Object.assign(camera,{left:-v*w/h,right:v*w/h,top:v,bottom:-v})
    camera.updateProjectionMatrix()
    renderer.setSize(w,h)
    render()
  }
  const observer=new ResizeObserver(resize)
  observer.observe(host)
  controls.addEventListener('change',render)
  const start=new T.Vector2(),ray=new T.Raycaster()

  const tip=document.createElement('div')
  tip.className='hint'
  tip.hidden=true
  host.append(tip)
  function hit(e:PointerEvent|MouseEvent){
    ray.setFromCamera(new T.Vector2(2*e.offsetX/canvas.clientWidth-1,1-2*e.offsetY/canvas.clientHeight),camera)
    const index=ray.intersectObject(mesh)[0]?.instanceId
    return index===undefined?undefined:boxes[index]
  }
  let focus=''
  let frame=0
  const canInspect=(b:typeof boxes[number])=>b.target==='attention' && b.title==='GQA' || b.target==='ffn' && b.title==='MoE'
  let active:typeof boxes[number]|undefined
  function highlight(item?:typeof active,force=false){
    if(!force && item===active)return
    active=item
    tip.hidden=!item
    canvas.style.cursor=item && (item.id>=0||canInspect(item))?'pointer':''
    boxes.forEach((b,i)=>{
      const color=new T.Color(b.color)
      if(item){
        if(b.target===item.target && b.id===item.id && b.title===item.title && b.detail===item.detail)color.set('#ff6140')
        else if(item.id<0 || b.id!==item.id)color.lerp(new T.Color('#eef4f3'),.62)
      }else if(focus){
        if(b.target===focus)color.set('#ff683b')
        else color.lerp(new T.Color('#e1ece9'),.72)
      }
      mesh.setColorAt(i,color)
    })
    mesh.instanceColor!.needsUpdate=true
    render()
    if(item){
      const layer=item.id>=0?item.id:selected
      tip.textContent=(layer>=0?'第 '+(layer+1)+' 层  ·  ':'')+item.title+'\n'+item.detail+(item.id>=0?'\n点击展开本层 ↗':canInspect(item)?'\n点击查看'+(item.title==='GQA'?' Q / K / V 分组':'专家路由')+' ↗':'')
    }
  }
  canvas.onpointermove=e=>{
    if(e.buttons || e.pointerType==='touch')return
    highlight(hit(e))
    if(!active)return
    const x=e.offsetX,y=e.offsetY
    tip.style.left=Math.max(4,x+tip.offsetWidth+20>host.clientWidth?x-tip.offsetWidth-16:x+16)+'px'
    tip.style.top=Math.max(4,Math.min(y+14,host.clientHeight-tip.offsetHeight-4))+'px'
  }
  const clear=()=>highlight()
  controls.addEventListener('start',()=>{cancelAnimationFrame(frame);clear();pause()})
  canvas.onpointerleave=clear
  canvas.onpointerdown=e=>{clear();start.set(e.clientX,e.clientY)}
  canvas.onclick=e=>{
    if(start.distanceTo(new T.Vector2(e.clientX,e.clientY))>4)return
    const item=hit(e)
    if(item && item.id>=0)select(item.id)
    else if(item && canInspect(item))inspect(item.title==='GQA'?'GQA':'MoE')
  }
  resize()
  return {
    focus:(id:string)=>{
      cancelAnimationFrame(frame)
      if(!id && !focus)return
      focus=id
      highlight(undefined,true)
      const b=boxes.find(b=>b.target===id)
      const y=b && id!=='rest'?b.matrix.elements[13]*.65:0
      const from=controls.target.clone(),offset=camera.position.clone().sub(from)
      const initial=camera.zoom, zoom=y?Math.max(1,Math.min(1.55,camera.right/5.5)):1
      const startTime=performance.now()
      function tick(now:number){
        const t=matchMedia('(prefers-reduced-motion: reduce)').matches?1:Math.min(1,(now-startTime)/480)
        const k=1-(1-t)**3
        controls.target.lerpVectors(from,new T.Vector3(0,y,0),k)
        camera.position.copy(controls.target).add(offset)
        camera.zoom=initial+(zoom-initial)*k
        camera.updateProjectionMatrix()
        controls.update()
        render()
        if(t<1)frame=requestAnimationFrame(tick)
      }
      frame=requestAnimationFrame(tick)
    },
    reset:()=>{cancelAnimationFrame(frame);clear();controls.reset();render()},
    destroy:()=>{
      cancelAnimationFrame(frame)
      observer.disconnect()
      controls.dispose()
      arrows.forEach(a=>a.dispose())
      mesh.dispose()
      geometry.dispose()
      material.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      host.replaceChildren()
    }
  }
}
