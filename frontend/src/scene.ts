import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {describe, type Model} from './model'

export function mount(host: HTMLElement, c: Model['config'], selected: number, select: (i:number)=>void) {
  const renderer = new T.WebGLRenderer({alpha:true,antialias:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  const canvas = renderer.domElement
  host.append(canvas)
  const scene = new T.Scene()
  const camera = new T.OrthographicCamera(-1,1,1,-1,.1,200)
  camera.position.set(10,6,19)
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
  const boxes: {matrix:T.Matrix4,color:string,id:number}[] = []
  function box(x:number,y:number,z:number,w:number,h:number,d:number,color:string,id=-1){
    boxes.push({matrix:new T.Matrix4().makeScale(w,h,d).setPosition(x,y,z),color,id})
  }
  const teal='#41b7a0', blue='#6496df', sand='#eda75e', plum='#ac8ddd', ink='#345164'
  const n=c.num_hidden_layers
  if(selected < 0){
    const step=10/n
    for(let i=0;i<n;i++){
      const y=(i+.5)*step-5
      const {moe,attention}=describe(c,i)
      const color=attention==='Linear'||attention.includes('128')?blue:teal
      box(-1.38,y,0,2.56,step*.68,2.35,color,i)
      if(moe){
        for(let j=0;j<6;j++) box(.26+j*.44,y,0,.38,step*.68,2.35,plum,i)
      }else box(1.38,y,0,2.56,step*.68,2.35,sand,i)
      if([0,Math.floor(n/2)-1,n-1].includes(i))label('L'+(i+1),3.95,y,.6)
    }
    for(const [y,name] of [[-5.64,'Embedding'],[5.48,c.model_type==='gpt3'?'LayerNorm':'RMSNorm'],[6.12,'LM Head']] as const){
      box(0,y,0,5.35,.18,2.36,ink)
      label(name,-4.55,y)
    }
  }else{
    const {moe,attention,ffn}=describe(c,selected)
    const norm=c.model_type==='gpt3'?'LayerNorm':'RMSNorm'
    for(const [y,name] of [[-5,'Input'],[-3.85,norm],[-2.25,attention],[-.65,'+'],[.55,norm],[2.3,ffn],[4,'+'],[5.2,'Output']] as const){
      label(name,-3.5,y)
      if(name==='+') box(0,y,0,.48,.34,.48,ink)
      else if(name===attention){
        const count=attention==='Linear'?c.linear_num_value_heads!:c.num_attention_heads
        const color=attention==='Linear'||attention.includes('128')?blue:teal
        for(let j=0;j<count;j++)box((j+.5-count/2)*5/count,y,0,4.4/count,.84,1.8,color)
      }else if(name===ffn && moe){
        const count=c.n_routed_experts!
        const cols=32,rows=count/cols
        for(let j=0;j<count;j++) box((j%cols-15.5)*.155,y,(Math.floor(j/cols)-rows/2)*.2,.13,.66,.166,plum)
        box(0,y,rows*.1+.15,4.96,.66,.21,sand)
      }else if(name===ffn){
        for(let j=-1;j<=1;j++)box(0,y+j*.34,0,j?4:5.4,.23,1.8,sand)
      }else box(0,y,0,4,.15,1.45,ink)
    }
    box(0,0,0,.05,10.4,.05,ink)
    for(const [a,b] of [[-5,-.65],[-.65,4]]){
      box(3.05,(a+b)/2,0,.065,b-a,.065,ink)
      for(const y of [a,b])box(1.525,y,0,3.05,.065,.065,ink)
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
    const v=Math.max(7.65,5.55*h/w)
    Object.assign(camera,{left:-v*w/h,right:v*w/h,top:v,bottom:-v})
    camera.updateProjectionMatrix()
    renderer.setSize(w,h)
    render()
  }
  const observer=new ResizeObserver(resize)
  observer.observe(host)
  controls.addEventListener('change',render)
  const start=new T.Vector2(),ray=new T.Raycaster()
  canvas.onpointerdown=e=>start.set(e.clientX,e.clientY)
  canvas.onclick=e=>{
    if(selected>=0 || start.distanceTo(new T.Vector2(e.clientX,e.clientY))>4)return
    ray.setFromCamera(new T.Vector2(2*e.offsetX/canvas.clientWidth-1,1-2*e.offsetY/canvas.clientHeight),camera)
    const index=ray.intersectObject(mesh)[0]?.instanceId
    if(index!==undefined && boxes[index].id>=0)select(boxes[index].id)
  }
  resize()
  return {
    reset:()=>{controls.reset();render()},
    destroy:()=>{
      observer.disconnect()
      controls.dispose()
      mesh.dispose()
      geometry.dispose()
      material.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      host.replaceChildren()
    }
  }
}
