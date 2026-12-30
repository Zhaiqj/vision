import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import type {build,Point,Part,Link} from './graph'
import {colors} from './graph'
import {atTime} from './architecture'

const vec=(p:Point)=>new T.Vector3(...p)
function track(points:Point[]){
  const path=new T.CurvePath<T.Vector3>()
  let prev=vec(points[0])
  for(let i=1;i<points.length;i++){
    const p=vec(points[i])
    if(i===points.length-1){path.add(new T.LineCurve3(prev,p));break}
    const next=vec(points[i+1])
    const r=Math.min(.32,p.distanceTo(prev)*.4,p.distanceTo(next)*.4)
    const a=p.clone().addScaledVector(prev.clone().sub(p).normalize(),r)
    const b=p.clone().addScaledVector(next.sub(p).normalize(),r)
    path.add(new T.LineCurve3(prev,a))
    path.add(new T.QuadraticBezierCurve3(a,p,b))
    prev=b
  }
  return path
}

function texture(glow:boolean){
  const el=document.createElement('canvas')
  el.width=el.height=128
  const ctx=el.getContext('2d')!
  if(glow){
    const grad=ctx.createRadialGradient(64,64,2,64,64,64)
    grad.addColorStop(0,'white')
    grad.addColorStop(.24,'#ffffff77')
    grad.addColorStop(1,'#ffffff00')
    ctx.fillStyle=grad
  }else ctx.fillStyle='#fafafa'
  ctx.fillRect(0,0,128,128)
  if(!glow){
    ctx.strokeStyle='#8494b1'
    for(let j=0;j<8;j++)for(let k=0;k<8;k++)ctx.strokeRect(j*16,k*16,16,16)
    ctx.lineWidth=5
    ctx.strokeStyle='white'
    ctx.strokeRect(0,0,128,128)
  }
  return new T.CanvasTexture(el)
}

export function mount(host:HTMLElement, graph:ReturnType<typeof build>,wide:boolean,activate:(part:Part)=>void,pause:()=>void,lab=false){
  const {cells,tags,links,stages,offsets}=graph
  const renderer=new T.WebGLRenderer({alpha:true,antialias:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.8))
  const canvas=renderer.domElement
  host.append(canvas)
  const scene=new T.Scene()
  const camera=new T.OrthographicCamera(-1,1,1,-1,.1,250)
  camera.position.set(7.5,10,23)
  const controls=new OrbitControls(camera,canvas)
  controls.minZoom=.5
  controls.maxZoom=6
  controls.zoomToCursor=true
  const light=new T.DirectionalLight('#f2fbff',2.7)
  light.position.set(-4,9,4)
  const rim=new T.DirectionalLight('#aca1ff',1.55)
  rim.position.set(4,3,-3)
  scene.add(light,rim,new T.HemisphereLight('#ddfaff','#898aba',1.04))
  const labels=tags.map(tag=>{
    const el=document.createElement('span')
    el.className='tag '+tag.style
    el.textContent=tag.text
    host.append(el)
    return {el,pos:vec(tag.pos)}
  })
  const material=new T.MeshStandardMaterial({roughness:.52,metalness:.18})
  const grid=texture(false),glow=texture(true)
  const surface=new T.MeshStandardMaterial({map:grid,roughness:.46,metalness:.12})
  const geometry=new T.BoxGeometry()
  const mesh=new T.InstancedMesh(geometry,[material,material,surface,material,material,material],cells.length)
  const base=cells.map(b=>new T.Color(b.color))
  cells.forEach((b,i)=>{
    mesh.setMatrixAt(i,new T.Matrix4().makeScale(...b.size).setPosition(...b.pos))
    mesh.setColorAt(i,base[i])
  })
  scene.add(mesh)
  const tracks=new Map<Link,ReturnType<typeof track>>()
  const pieces:T.Mesh[]=[]
  const cone=new T.ConeGeometry(.093,.24,8)
  const up=new T.Vector3(0,1,0)
  for(const link of links){
    const curve=track(link.points)
    tracks.set(link,curve)
    const mat=new T.MeshBasicMaterial({color:link.color,transparent:true,opacity:link.thin?.48:.92})
    const tube=new T.Mesh(new T.TubeGeometry(curve,48,link.thin?.012:.024,5,false),mat)
    pieces.push(tube)
    if(link.arrow){
      const arrow=new T.Mesh(cone,mat)
      const t=link.points.length>2?.55:.48
      arrow.position.copy(curve.getPoint(t))
      arrow.quaternion.setFromUnitVectors(up,curve.getTangent(t))
      pieces.push(arrow)
    }
  }
  scene.add(...pieces)
  const floor=new T.GridHelper(32,32,'#344962','#28405a')
  floor.position.y=-6.62
  floor.material.transparent=true
  floor.material.opacity=.24
  scene.add(floor)
  const sparkGeo=new T.SphereGeometry(1,12,8)
  const sparkMat=new T.MeshBasicMaterial({depthTest:false,transparent:true})
  const sparks=new T.InstancedMesh(sparkGeo,sparkMat,24*Math.max(...stages.map(s=>s.paths.length)))
  sparks.frustumCulled=false
  sparks.renderOrder=4
  scene.add(sparks)
  const halo=new T.Sprite(new T.SpriteMaterial({map:glow,color:'#ffbf49',depthTest:false,transparent:true,blending:T.AdditiveBlending}))
  halo.scale.setScalar(1.18)
  halo.renderOrder=5
  scene.add(halo)
  const marker=document.createElement('span')
  marker.className='marker'
  const tip=document.createElement('div')
  tip.className='hint'
  tip.hidden=true
  host.append(marker,tip)
  const cursor=new T.Vector3()
  const tmp=new T.Vector3()
  function locate(el:HTMLElement,point:T.Vector3){
    const p=tmp.copy(point).project(camera)
    el.style.left='clamp(32px, '+(p.x+1)*50+'%, calc(100% - 32px))'
    el.style.visibility=Math.abs(p.x)>1.05?'hidden':'visible'
    el.style.top=(1-p.y)*50+'%'
  }
  function draw(){
    renderer.render(scene,camera)
    locate(marker,cursor)
  }
  function position(){
    draw()
    for(const {el,pos} of labels)locate(el,pos)
  }
  function resize(){
    const w=host.clientWidth,h=host.clientHeight
    if(!w||!h)return
    const v=Math.max(7.26,(wide?8.22:6.2)*h/w)
    Object.assign(camera,{left:-v*w/h,right:v*w/h,top:v,bottom:-v})
    camera.updateProjectionMatrix()
    renderer.setSize(w,h)
    position()
  }
  const observer=new ResizeObserver(resize)
  observer.observe(host)
  controls.addEventListener('change',position)
  let hovered:Part|undefined,active:Part|undefined
  const white=new T.Color('#f1ffff')
  const col=new T.Color()
  function paint(){
    cells.forEach(({part},i)=>{
      col.copy(base[i])
      if(hovered)hovered===part?col.lerp(white,.57):col.multiplyScalar(.43)
      else if(part===active)col.lerp(white,.22)
      mesh.setColorAt(i,col)
    })
    mesh.instanceColor!.needsUpdate=true
  }
  const durations=stages.map(s=>s.duration)
  const mat4=new T.Matrix4()
  const warm=new T.Color(colors.route),pink=new T.Color(colors.skip),lavender=new T.Color('#d5c6ff')
  function seek(seconds:number,token:string){
    const {i,t}=atTime(durations,seconds)
    const stage=stages[i]
    if(active!==stage.part){
      cells.forEach((cell,index)=>{
        if(cell.part===active)mesh.setMatrixAt(index,mat4.makeScale(...cell.size).setPosition(...cell.pos))
      })
      active=stage.part
      paint()
    }
    if(marker.textContent!==token)marker.textContent=token
    const lit=Math.sin(Math.PI*t)
    cells.forEach((cell,index)=>{
      if(cell.part!==stage.part)return
      // Lift the active module as the stream arrives, keeping ports fixed.
      const [x,y,z]=cell.pos
      mesh.setMatrixAt(index,mat4.makeScale(...cell.size).setPosition(x,y+.075*lit,z+.17*lit))
    })
    mesh.instanceMatrix.needsUpdate=true
    let k=0
    stage.paths.forEach((link,j)=>{
      const curve=tracks.get(link)!
      const [start,scale]=(link.color===colors.skip||link.color===colors.route) && j>0?offsets.get(stage)??[0,1]:[0,1]
      const progress=Math.min(1,start+scale*t)
      const color=!j||link.color===colors.route?warm:link.color===colors.skip?pink:lavender
      const len=j?7:22
      for(let s=0;s<len;s++){
        const u=progress-s*.043/curve.getLength()
        if(u<0)break
        const v=curve.getPoint(u)
        if(!j&&!s){cursor.copy(v);halo.position.copy(v)}
        const r=s===0?(j?.088:.145):(j?.044:.082)*(1-s/len)
        sparks.setMatrixAt(k,mat4.makeScale(r,r,r).setPosition(v))
        sparks.setColorAt(k++,s?color:white)
      }
    })
    sparks.count=k
    sparks.instanceMatrix.needsUpdate=true
    sparks.instanceColor!.needsUpdate=true
    draw()
  }
  const start=new T.Vector2(),ray=new T.Raycaster()
  function hit(e:MouseEvent){
    ray.setFromCamera(new T.Vector2(e.offsetX/canvas.clientWidth*2-1,1-e.offsetY/canvas.clientHeight*2),camera)
    const id=ray.intersectObject(mesh)[0]?.instanceId
    return id===undefined?undefined:cells[id]
  }
  const clickable=(p:Part)=>lab || (wide?p.layer>=0:!!p.inspect)
  function clear(){
    if(!hovered)return
    hovered=undefined
    canvas.style.cursor=''
    tip.hidden=true
    paint();draw()
  }
  canvas.onpointermove=e=>{
    if(e.buttons||e.pointerType==='touch')return
    const cell=hit(e)
    if(!cell){clear();return}
    const item=cell.part
    if(item!==hovered||(cell.info??'')!==tip.dataset.reading){
      hovered=item
      tip.dataset.reading=cell.info??''
      canvas.style.cursor=clickable(item)?'pointer':'grab'
      tip.textContent=(item.layer>=0?'L'+(item.layer+1)+'  /  ':'')+item.name+'\n'+(cell.info?cell.info+'\n':'')+item.note+
        (clickable(item)?lab?'\n点击定位到这一步':wide?'\n点击展开这一层 ↗':'\n点击查看计算示例 ↗':'')
      tip.hidden=false
      paint();draw()
    }
    tip.style.left=Math.max(4,e.offsetX+tip.offsetWidth+24>host.clientWidth?e.offsetX-tip.offsetWidth-14:e.offsetX+14)+'px'
    tip.style.top=Math.max(4,Math.min(e.offsetY+10,host.clientHeight-tip.offsetHeight-4))+'px'
  }
  controls.addEventListener('start',()=>{clear();pause()})
  canvas.onpointerleave=clear
  canvas.onpointerdown=e=>{clear();start.set(e.clientX,e.clientY)}
  canvas.onclick=e=>{
    if(start.distanceTo(new T.Vector2(e.clientX,e.clientY))>4)return
    const part=hit(e)?.part
    if(part && clickable(part))activate(part)
  }
  resize()
  return {seek, reset:()=>{controls.reset();position()},
    zoom:(factor:number)=>{camera.zoom=T.MathUtils.clamp(camera.zoom*factor,.5,6);camera.updateProjectionMatrix();position()},
    destroy:()=>{
      observer.disconnect()
      controls.dispose()
      for(const item of pieces){
        item.geometry.dispose()
        ;(item.material as T.Material).dispose()
      }
      for(const obj of [mesh,geometry,material,surface,grid,glow,sparks,sparkMat,sparkGeo,halo.material,floor])obj.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      host.replaceChildren()
    }}
}
