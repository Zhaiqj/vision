import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {EffectComposer} from 'three/examples/jsm/postprocessing/EffectComposer.js'
import {RenderPass} from 'three/examples/jsm/postprocessing/RenderPass.js'
import {UnrealBloomPass} from 'three/examples/jsm/postprocessing/UnrealBloomPass.js'
import {describe, type Model} from './model'

const ink = '#123642', teal = '#1fd6ae', blue = '#4d9bff', sand = '#ffb257', plum = '#b07cff'
const bypass = '#8b5cf6', flowColor = '#6fffe0', dim = '#0b2a33'

function gradient(stops: [number, string][]) {
  const canvas = document.createElement('canvas')
  canvas.width = 2
  canvas.height = 512
  const ctx = canvas.getContext('2d')!
  const g = ctx.createLinearGradient(0, 0, 0, 512)
  stops.forEach(([at, color]) => g.addColorStop(at, color))
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 2, 512)
  const texture = new T.CanvasTexture(canvas)
  texture.colorSpace = T.SRGBColorSpace
  return texture
}

function flowTexture() {
  const canvas = document.createElement('canvas')
  canvas.width = 8
  canvas.height = 256
  const ctx = canvas.getContext('2d')!
  const g = ctx.createLinearGradient(0, 256, 0, 0)
  g.addColorStop(0, 'rgba(111,255,224,0)')
  g.addColorStop(.42, 'rgba(111,255,224,.9)')
  g.addColorStop(.58, 'rgba(111,255,224,.9)')
  g.addColorStop(1, 'rgba(111,255,224,0)')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 8, 256)
  const t = new T.CanvasTexture(canvas)
  t.wrapS = t.wrapT = T.RepeatWrapping
  t.repeat.set(1, 4)
  return t
}

function halo() {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 128
  const ctx = canvas.getContext('2d')!
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64)
  g.addColorStop(0, 'rgba(255,255,255,1)')
  g.addColorStop(.25, 'rgba(255,255,255,.7)')
  g.addColorStop(1, 'rgba(255,255,255,0)')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 128, 128)
  return new T.CanvasTexture(canvas)
}

/**
 * 一个模型只创建一次渲染器与场景。切换层时只重建内容组，
 * 避免反复销毁 WebGL 上下文造成的闪烁与上下文丢失。
 */
export function mount(host: HTMLElement, c: Model['config'], select: (i:number)=>void, inspect:(type:'GQA'|'MoE')=>void, pause:()=>void) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches
  const renderer = new T.WebGLRenderer({antialias:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
  renderer.toneMapping = T.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.14
  const canvas = renderer.domElement
  host.append(canvas)

  const backdrop = gradient([[0,'#061219'],[.55,'#0a1f27'],[1,'#0e2b36']])
  const scene = new T.Scene()
  scene.background = backdrop
  scene.fog = new T.Fog('#0a1f27', 26, 58)

  const camera = new T.OrthographicCamera(-1,1,1,-1,.1,200)
  camera.position.set(6.5,4,20)
  const controls = new OrbitControls(camera, canvas)
  controls.enableDamping = true
  controls.dampingFactor = .08
  controls.minZoom = .4
  controls.maxZoom = 12
  controls.zoomToCursor = true
  controls.target.set(0,.55,0)
  controls.saveState()

  scene.add(new T.HemisphereLight('#9fe8ff', '#0a1a21', 1.35))
  const key = new T.DirectionalLight('#ffffff', 2.6)
  key.position.set(-7, 12, 9)
  scene.add(key)
  const rim = new T.DirectionalLight('#7c5cff', 1.1)
  rim.position.set(8, 3, -7)
  scene.add(rim)

  const grid = new T.GridHelper(46, 46, '#1d5560', '#123540')
  const gridMaterial = grid.material as T.Material
  gridMaterial.transparent = true
  gridMaterial.opacity = .5
  grid.position.y = -6.55
  scene.add(grid)

  const labels: [HTMLSpanElement, T.Vector3][] = []
  function label(text:string, x:number, y:number, z=0) {
    const el = document.createElement('span')
    el.textContent = text
    el.className = 'tag'
    host.append(el)
    labels.push([el, new T.Vector3(x,y,z)])
  }

  const geometry = new T.BoxGeometry()
  const material = new T.MeshStandardMaterial({roughness:.38, metalness:.28, emissive:new T.Color('#06222b'), emissiveIntensity:.9})
  type Item = {matrix:T.Matrix4; base:T.Color; id:number; target:string; title:string; detail:string}
  let title = '', detail = '', target = ''
  function part(name:string, info:string){ title=name; detail=info }
  let boxes: Item[] = []
  function box(x:number,y:number,z:number,w:number,h:number,d:number,color:string,id=-1){
    boxes.push({matrix:new T.Matrix4().makeScale(w,h,d).setPosition(x,y,z), base:new T.Color(color), id, target, title, detail})
  }

  const n = c.num_hidden_layers
  const norm = c.model_type === 'gpt3' ? 'LayerNorm' : 'RMSNorm'
  let arrows: T.ArrowHelper[] = []
  function arrow(x:number, a:number, b:number, dx=0, color='#1fd6ae'){
    const dir = new T.Vector3(dx, b-a, 0)
    const length = dir.length()
    const flow = new T.ArrowHelper(dir.normalize(), new T.Vector3(x,a,0), length, color, Math.min(.23, length*.55), .21)
    arrows.push(flow)
    scene.add(flow)
  }
  let plates: T.Mesh[] = []
  let mesh: T.InstancedMesh | null = null
  let layerYs: number[] = []
  let currentLayer = 0
  let flashes: {y:number;t:number}[] = []
  let flashing = false

  function clearContent(){
    arrows.forEach(a=>{ scene.remove(a); a.dispose() })
    plates.forEach(p=>{ scene.remove(p); p.geometry.dispose(); (p.material as T.Material).dispose() })
    if (mesh) { scene.remove(mesh); mesh.dispose() }
    labels.forEach(([el])=>el.remove())
    arrows = []; plates = []; boxes = []; labels.length = 0; layerYs = []; flashes = []
    title = ''; detail = ''; target = ''
  }

  function build(selected: number){
    clearContent()

    if (selected < 0) {
      const cuts = c.loop_layers ? [0, c.loop_prelude_layers!, c.loop_prelude_layers!+c.loop_layers, n] : [0, Math.floor(n/4), Math.floor(n/2), Math.floor(3*n/4), n]
      const groups = cuts.length-1, pitch = 9.52/groups, height = pitch-.66
      const secondary = c.schedule?.find(t=>t!==c.schedule![0])
      for (let g=0; g<groups; g++) {
        const first = cuts[g], end = cuts[g+1]
        const base = -4.62+g*pitch, step = height/(end-first)
        label('L'+(first+1)+' – '+end, -4.5, base+height/2)
        if (c.encoder_layers) label(first<c.encoder_layers?'编码':'解码', 4.4, base+height/2)
        if (c.loop_layers) label(['前段','循环 ×'+c.loop_cycles,'尾段'][g], 4.55, base+height/2)
        if (g) arrow(0, base-.56, base-.09)
        const plate = new T.Mesh(new T.BoxGeometry(8.4, height+.35, .16), new T.MeshBasicMaterial({color:'#0f2c36', transparent:true, opacity:.55}))
        plate.position.set(0, base+height/2, -1.05)
        scene.add(plate)
        plates.push(plate)
        for (let i=first; i<end; i++) {
          target = i===0 ? 'first' : 'rest'
          const y = base+(i-first+.5)*step
          layerYs.push(y)
          const {moe, attention, ffn, note, feed} = describe(c, i)
          const accent = attention===secondary || attention==='Linear' || attention.includes('128')
          part(attention+' 注意力', note)
          box(-1.86, y, 0, 3.05, step*.73, 1.45, accent?blue:teal, i)
          box(-3.78, y, .92, .14, step*.8, .3, accent?blue:teal, -1)
          target = 'rest'
          part(ffn+' 前馈网络', feed)
          if (moe) {
            for (let j=0; j<10; j++) box(.58+j*.315, y, 0, .26, step*.73, 1.45, plum, i)
          } else box(1.86, y, 0, 3.05, step*.73, 1.45, sand, i)
        }
      }
      label('注意力', -1.86, -5.03)
      label('前馈网络', 1.86, -5.03)
      for (const [y,name,info] of [[-5.95,'词嵌入','将 Token ID 映射成 '+c.hidden_size+' 维向量。'],[5.1,norm,'输出投影前的最终归一化。'],[6.05,'LM Head','将隐藏状态投影为词表中各个 Token 的分数。']] as const) {
        target = y<0 ? 'embed' : y<6 ? 'final' : 'head'
        part(name, info)
        box(0, y, 0, 6.75, .22, 1.45, ink)
        label(name, -4.55, y)
      }
      arrow(0, -5.8, -4.75)
      arrow(0, 4.35, 4.9)
      arrow(0, 5.28, 5.86)
    } else {
      const {moe, attention, ffn, note, feed} = describe(c, selected)
      const steps = [
        [-5.9,'输入','接收 '+c.hidden_size+' 维隐藏状态。',.1],
        [-4.6,norm,'注意力计算前的归一化。',.1],
        [-2.95,attention,note,.44],
        [-1.22,'残差相加','把输入与注意力输出相加。',.24],
        [.3,norm,'前馈计算前的归一化。',.1],
        [2.2,ffn,feed,.52],
        [4.1,'残差相加','把第一次相加的结果与前馈输出相加。',.24],
        [5.8,'输出','传给下一层或最终归一化。',.1]
      ] as const
      steps.forEach(([y,name,info,r], i) => {
        target = ['input','norm1','attention','add1','norm2','ffn','add2','output'][i]
        part(name, info)
        label(name, -4.16, y)
        if (i) arrow(0, steps[i-1][0]+steps[i-1][3], y-r-.06)
        if (name==='残差相加') {
          box(0,y,0,.56,.48,.48,ink)
          label('＋',0,y,.26)
        } else if (name===attention) {
          if (attention==='DeltaNet') {
            for (let r=0; r<6; r++) for (let col=0; col<12; col++)
              box(-1.98+col*.36, y-.3+r*.15, 0, .3, .12, 1.2, (r*7+col*3)%5?'#1fd6ae':'#0b4a44')
            label('状态 S（固定大小）', -.1, y+.72, .1)
            label('键 k', 2.35, y-.2, .1)
            label('值 v', 2.35, y-.56, .1)
          } else if (attention==='QSA') {
            for (let g=0; g<16; g++) for (let t=0; t<4; t++)
              box(-1.94+g*.263+t*.06, y, 0, .05, .72, 1.2, g<8?'#4d9bff':'#071318')
            label('索引器：4 Token 一组', -.1, y+.72, .1)
            label('选中组', 2.0, y+.72, .1)
          } else {
            const q = attention==='Linear' ? c.linear_num_value_heads! : c.num_attention_heads
            const kv = c.num_key_value_heads && c.num_key_value_heads < q ? c.num_key_value_heads : q
            const per = q/kv
            const cols = [teal, blue, sand]
            ;['Q','K','V'].forEach((nm,i)=>{
              box(-2.55+i*.6, y-.1, 0, .4, 1.1, 1.2, cols[i], -1)
              label(nm, -2.55+i*.6, y+.88, .1)
            })
            for (let j=0; j<q; j++){
              const g = Math.floor(j/per)
              box(-.75+j*(2.5/q), y-.22, 0, 2.5/q*.68, .5, 1.2, g%2?teal:'#0f6d68', -1)
            }
            for (let j=0; j<kv; j++)
              box(-.75+(j+.5)*(2.5/kv), y-.72, 0, 2.5/kv*.6, .22, 1.2, blue, -1)
            for (let r=0; r<6; r++) for (let col=0; col<6; col++)
              box(1.42+col*.18, y-.64+r*.18, 0, .145, .145, .145, col<=r?(col===r?'#ffb257':'#1fd6ae'):'#0b2a33', -1)
            label('QKᵀ · 掩码', 1.72, y+.78, .1)
            label('softmax', 1.72, y-1.0, .1)
          }
        } else if (name===ffn && moe) {
          const count = Math.min(c.n_routed_experts!, 96), cols = 24, rows = Math.ceil(count/cols), depth = 1.85/rows
          for (let j=0; j<count; j++) box((j%cols-11.5)*.205, y, (Math.floor(j/cols)+.5-rows/2)*depth, .17, .66, depth*.78, plum)
          if (c.n_shared_experts) box(0, y-.56, 0, 4.96, .1, .5, sand)
        } else if (name===ffn) {
          for (let j=-1; j<=1; j++) box(0, y+j*.34, 0, j?4:5.4, .23, 1.8, sand)
        } else box(0,y,0,4,.15,1.45,ink)
      })
      for (const [a,b] of [[-5.9,-1.22],[-1.22,4.1]]) {
        const startX = a===-5.9 ? 2 : 0, startY = a===-5.9 ? a : a+.45
        arrow(startX, startY, startY, 3.65-startX, bypass)
        arrow(3.65, startY, b, 0, bypass)
        arrow(3.65, b, b, -3.3, bypass)
        label(c.hc_count?'混合 ×'+c.hc_count:c.model_type==='kimi_linear'?'AttnRes':'残差', 4.3, (a+b)/2)
      }
    }

    finish()
  }

  function finish(){
    mesh = new T.InstancedMesh(geometry, material, boxes.length)
    boxes.forEach(({matrix, base}, i) => { mesh!.setMatrixAt(i, matrix); mesh!.setColorAt(i, base) })
    scene.add(mesh)
    highlight(undefined, true)
    render()
  }

  /** 注意力机制放大视图：把当前层的注意力结构画开。 */
  function buildAttention(){
    clearContent()
    ;(flow.material as T.MeshBasicMaterial).opacity = 0
    ;(flowGlow.material as T.MeshBasicMaterial).opacity = 0
    const layer = Math.max(0, currentLayer)
    const {attention} = describe(c, layer)
    const q = attention==='Linear' ? c.linear_num_value_heads! : c.num_attention_heads
    const kv = c.num_key_value_heads && c.num_key_value_heads < q ? c.num_key_value_heads : q
    const per = Math.max(1, Math.round(q/kv))

    // 输入与归一化
    target = 'input'; part('输入', '接收 '+c.hidden_size+' 维隐藏状态。')
    box(0, -5.5, 0, 7.4, .18, 1.2, ink)
    label('输入 x', -4.5, -5.5)
    target = 'norm1'; part('RMSNorm', '注意力计算前的归一化。')
    box(0, -4.9, 0, 5.6, .14, 1.2, ink)
    label('RMSNorm', -4.5, -4.9)

    if (attention==='DeltaNet') {
      target = 'attention'; part('DeltaNet 状态更新', '固定大小的状态矩阵，按门控衰减旧状态，再用当前键值改写。')
      for (let r=0; r<8; r++) for (let col=0; col<12; col++)
        box(-2.75+col*.46, -2.5+r*.36, 0, .4, .3, 1.2, (r*5+col*7)%4?'#1fd6ae':'#0b4a44')
      label('状态 S · 固定大小', 0, .85, .1)
      box(-3.35, -1.05, 0, .12, 3.2, .5, '#8b5cf6')
      box(3.35, -1.05, 0, .12, 3.2, .5, '#4d9bff')
      label('衰减', -3.35, .85, .1)
      label('写入', 3.35, .85, .1)
      label('键 k', -1.3, -3.2, .1)
      label('值 v', 1.3, -3.2, .1)
      box(0, 1.7, 0, 5.6, .2, 1.2, ink)
      label('输出', -3.6, 1.7)
      box(0, 2.6, 0, .56, .48, .48, ink)
      label('＋', 0, 2.6, .26)
    } else if (attention==='QSA') {
      target = 'attention'; part('QSA 候选筛选', '索引器把上下文分组，为当前查询挑选最多 512 组。')
      for (let g=0; g<16; g++) for (let t=0; t<4; t++)
        box(-2.6+g*.34+t*.07, -2.2, 0, .05, 1.5, 1.2, g<8?'#4d9bff':'#071318')
      label('上下文分组：4 Token 一组', 0, -3.35, .1)
      label('选中组（最多 512）', 1.6, -.9, .1)
      for (let g=0; g<8; g++) box(-2.55+g*.34, -.9, 0, .28, .1, 1.2, '#4d9bff')
    } else {
      target = 'attention'; part(attention+' 注意力', '查询、键、值投影与头分组。')
      for (let j=0; j<q; j++){
        const g = Math.floor(j/per)
        box(-3.9+j*(2.6/q), -3.0, 0, 2.6/q*.72, 1.3, 1.2, g%2?teal:'#0f6d68')
      }
      for (let j=0; j<kv; j++) box(-1.05+j*.2, -3.0, 0, .15, 1.3, 1.2, blue)
      for (let j=0; j<kv; j++) box(.75+j*.2, -3.0, 0, .15, 1.3, 1.2, sand)
      label('查询 Q · '+q+' 头', -2.7, -2.05, .1)
      label('键 K · '+kv, -.25, -2.05, .1)
      label('值 V · '+kv, 1.55, -2.05, .1)
      for (let g=0; g<kv; g++) box(-3.9+(g+.5)*(2.6/kv), -3.75, 0, 2.6/kv*.8, .07, 1.2, '#8b5cf6')
      label('每 '+per+' 个查询头共享 1 组键值', -2.2, -4.25, .1)

      target = 'add1'; part('QKᵀ 与掩码', '查询与键做点积，因果掩码遮住未来位置。')
      for (let r=0; r<8; r++) for (let col=0; col<8; col++)
        box(1.85+col*.2, -.85+r*.2, 0, .16, .16, .16, col<=r?(col===r?'#ffb257':'#1fd6ae'):'#0b2a33')
      label('QKᵀ · 因果掩码', 2.65, 1.05, .1)
      for (let j=0; j<8; j++) box(1.85+j*.2, 1.7+((j*7)%5)*.05, 0, .14, .2+((j*7)%5)*.1, .3, '#1fd6ae')
      label('softmax', 2.65, 2.4, .1)

      target = 'add2'; part('加权和与输出', '按权重聚合值向量，再投影回隐藏维度。')
      box(0, 3.1, 0, 5.6, .2, 1.2, ink)
      label('加权和 → 输出投影', -3.6, 3.1)
      target = 'output'; part('残差相加', '把注意力输出加回输入。')
      box(0, 3.9, 0, .56, .48, .48, ink)
      label('＋', 0, 3.9, .26)
      label('输出', -4.5, 4.7, .1)
      box(0, 4.7, 0, 6.4, .18, 1.2, ink)
    }
    finish()
  }

  // Ambient data flow along the main path.
  const pulseCount = reduced ? 0 : 16
  const pulseGeometry = new T.SphereGeometry(.075, 8, 8)
  const pulseMaterial = new T.MeshBasicMaterial({color:flowColor, transparent:true, opacity:.85, blending:T.AdditiveBlending, depthWrite:false})
  const pulseMesh = new T.InstancedMesh(pulseGeometry, pulseMaterial, Math.max(1, pulseCount))
  pulseMesh.count = pulseCount
  const seeds = Array.from({length:pulseCount}, (_, i) => ({phase:i/pulseCount, speed:.09+((i*7)%5)*.012}))
  scene.add(pulseMesh)
  const dummy = new T.Object3D()

  const haloTexture = halo()
  const marker = new T.Sprite(new T.SpriteMaterial({map:haloTexture, color:'#5fffe0', transparent:true, opacity:.8, blending:T.AdditiveBlending, depthWrite:false, depthTest:false}))
  marker.scale.setScalar(.78)
  marker.visible = false
  scene.add(marker)
  const markerTarget = new T.Vector3(0, 0, 1.2)
  let arrivedFor = ''
  const rings: {s:T.Sprite;t:number}[] = []
  function ring(at:T.Vector3){
    const s = new T.Sprite(new T.SpriteMaterial({map:haloTexture, color:'#8dffe9', transparent:true, opacity:.85, blending:T.AdditiveBlending, depthWrite:false, depthTest:false}))
    s.position.copy(at)
    s.scale.setScalar(.5)
    scene.add(s)
    rings.push({s, t:0})
  }
  const trail = Array.from({length:5},(_,i)=>{
    const s = new T.Sprite(new T.SpriteMaterial({map:haloTexture, color:'#5fffe0', transparent:true, opacity:.26-i*.045, blending:T.AdditiveBlending, depthWrite:false, depthTest:false}))
    s.scale.setScalar(.5-i*.07)
    s.visible = false
    scene.add(s)
    return s
  })

  const composer = new EffectComposer(renderer)
  composer.addPass(new RenderPass(scene, camera))
  const bloom = new UnrealBloomPass(new T.Vector2(1,1), .62, .55, .58)
  composer.addPass(bloom)

  // 主路径上的常驻数据流：向上滚动的光带，贯穿嵌入到 LM Head。
  const flowTex = flowTexture()
  const flow = new T.Mesh(new T.PlaneGeometry(.18, 12.6), new T.MeshBasicMaterial({map:flowTex, transparent:true, opacity:.5, blending:T.AdditiveBlending, depthWrite:false}))
  flow.position.set(0, 0, .95)
  scene.add(flow)
  const flowGlow = new T.Mesh(new T.PlaneGeometry(.85, 12.6), new T.MeshBasicMaterial({map:flowTex, transparent:true, opacity:.13, blending:T.AdditiveBlending, depthWrite:false}))
  flowGlow.position.set(0, 0, .94)
  scene.add(flowGlow)

  const projected = new T.Vector3()
  function syncLabels(){
    camera.updateMatrixWorld()
    for (const [el, pos] of labels) {
      projected.copy(pos).project(camera)
      const visible = projected.x>-1.02 && projected.x<1.02 && projected.y>-1.02 && projected.y<1.02
      el.style.display = visible ? '' : 'none'
      el.style.left = (projected.x+1)*50+'%'
      el.style.top = (1-projected.y)*50+'%'
    }
  }
  function draw(){ composer.render() }
  function render(){ draw(); syncLabels() }

  function resize(){
    const w = host.clientWidth, h = host.clientHeight
    if (!w || !h) return
    const v = Math.max(6.75, 5.9*h/w)
    camera.left = -v*w/h; camera.right = v*w/h; camera.top = v; camera.bottom = -v
    camera.updateProjectionMatrix()
    renderer.setSize(w, h)
    composer.setSize(w, h)
    render()
  }
  const observer = new ResizeObserver(resize)
  observer.observe(host)

  const start = new T.Vector2(), ray = new T.Raycaster()
  const tip = document.createElement('div')
  tip.className = 'hint'
  tip.hidden = true
  host.append(tip)

  function hit(e:PointerEvent|MouseEvent){
    if (!mesh) return undefined
    ray.setFromCamera(new T.Vector2(2*e.offsetX/canvas.clientWidth-1, 1-2*e.offsetY/canvas.clientHeight), camera)
    const index = ray.intersectObject(mesh)[0]?.instanceId
    return index===undefined ? undefined : boxes[index]
  }
  let focus = ''
  let loop = 0, tween = 0
  const canInspect = (b:Item) => (b.target==='attention' && b.title==='GQA') || (b.target==='ffn' && b.title==='MoE')
  let active: Item|undefined
  const tint = new T.Color(), dimmed = new T.Color(dim), hot = new T.Color('#ff7a45')
  function applyFlashes(){
    if (!mesh) return
    boxes.forEach((b, i) => {
      tint.copy(b.base)
      let boost = 0
      for (const f of flashes) if (Math.abs(b.matrix.elements[13]-f.y) < .34) boost = Math.max(boost, f.t)
      if (boost) tint.lerp(hot, boost*.55)
      mesh!.setColorAt(i, tint)
    })
    mesh.instanceColor!.needsUpdate = true
    flashing = true
  }

  function highlight(item?:Item, force=false){
    if (!mesh) return
    if (!force && item===active) return
    active = item
    tip.hidden = !item
    canvas.style.cursor = item && (item.id>=0 || canInspect(item)) ? 'pointer' : ''
    boxes.forEach((b, i) => {
      tint.copy(b.base)
      const bright = b.base.r+b.base.g+b.base.b > .9
      if (item) {
        if (b.target===item.target && b.id===item.id && b.title===item.title && b.detail===item.detail) { if (bright) tint.lerp(hot, .3) }
        else if (item.id<0 || b.id!==item.id) tint.lerp(dimmed, .55)
      } else if (focus) {
        if (b.target===focus) { if (bright) tint.lerp(hot, .3) }
        else tint.lerp(dimmed, .7)
      }
      mesh!.setColorAt(i, tint)
    })
    mesh.instanceColor!.needsUpdate = true
    draw()
    syncLabels()
    if (item) {
      const layer = item.id>=0 ? item.id : -1
      tip.textContent = (layer>=0?'第 '+(layer+1)+' 层  ·  ':'')+item.title+'\n'+item.detail+(item.id>=0?'\n点击展开本层 ↗':canInspect(item)?'\n点击查看'+(item.title==='GQA'?' Q / K / V 分组':'专家路由')+' ↗':'')
    }
  }

  canvas.onpointermove = e => {
    if (e.buttons || e.pointerType==='touch') return
    highlight(hit(e))
    if (!active) return
    const x = e.offsetX, y = e.offsetY
    tip.style.left = Math.max(4, x+tip.offsetWidth+20>host.clientWidth ? x-tip.offsetWidth-16 : x+16)+'px'
    tip.style.top = Math.max(4, Math.min(y+14, host.clientHeight-tip.offsetHeight-4))+'px'
  }
  const clear = () => highlight()
  controls.addEventListener('start', () => { cancelAnimationFrame(tween); clear(); pause() })
  canvas.onpointerleave = clear
  canvas.onpointerdown = e => { clear(); start.set(e.clientX, e.clientY) }
  canvas.onclick = e => {
    if (start.distanceTo(new T.Vector2(e.clientX, e.clientY)) > 4) return
    const item = hit(e)
    if (item && item.id>=0) select(item.id)
    else if (item && canInspect(item)) inspect(item.title==='GQA' ? 'GQA' : 'MoE')
  }

  let clock = performance.now()
  function tick(now:number){
    const dt = Math.min(.05, (now-clock)/1000)
    clock = now
    controls.update()
    if (pulseCount) {
      const t = now/1000
      seeds.forEach((s, i) => {
        const p = (t*s.speed + s.phase) % 1
        dummy.position.set(0, -5.75+p*11.7, .3)
        dummy.scale.setScalar(.55+.5*Math.sin(p*Math.PI))
        dummy.updateMatrix()
        pulseMesh.setMatrixAt(i, dummy.matrix)
      })
      pulseMesh.instanceMatrix.needsUpdate = true
    }
    if (marker.visible) {
      const prevY = marker.position.y
      const dy = markerTarget.y - marker.position.y
      if (Math.abs(dy) > .05) marker.position.y += Math.sign(dy)*Math.min(Math.abs(dy), dt*4.2)
      else marker.position.x += (markerTarget.x-marker.position.x)*Math.min(1, dt*6)
      for (const ly of layerYs) if ((prevY-ly)*(marker.position.y-ly) < 0) flashes.push({y:ly, t:1})
      marker.scale.setScalar(.7+.1*Math.sin(now/260))
      trail.forEach((s, i) => {
        s.visible = true
        const lead = i ? trail[i-1].position : marker.position
        s.position.lerp(lead, Math.min(1, dt*9))
      })
      if (arrivedFor!==focus && Math.abs(marker.position.y-markerTarget.y)<.08 && Math.abs(marker.position.x-markerTarget.x)<.08){
        arrivedFor = focus
        ring(marker.position.clone())
      }
    } else trail.forEach(s => { s.visible = false })
    flashes.forEach(f=>{ f.t -= dt*2.1 })
    flashes = flashes.filter(f=>f.t>0)
    if (flashes.length) applyFlashes()
    else if (flashing) { flashing = false; highlight(active, true) }
    rings.forEach(r=>{ r.t += dt; r.s.scale.setScalar(.5+r.t*3.4); ;(r.s.material as T.SpriteMaterial).opacity = Math.max(0, .85-r.t*1.15) })
    for (let i=rings.length-1; i>=0; i--) if (rings[i].t>.95){ scene.remove(rings[i].s); (rings[i].s.material as T.Material).dispose(); rings.splice(i,1) }
    flowTex.offset.y -= dt*.22
    draw()
    syncLabels()
    loop = requestAnimationFrame(tick)
  }

  resize()
  if (!reduced) loop = requestAnimationFrame(tick)

  return {
    setLayer:(selected:number) => { focus=''; currentLayer = Math.max(0, selected); build(selected) },
    showAttention:() => {
      focus=''; buildAttention()
      controls.target.set(0, -.4, 0)
      camera.position.set(4.0, 2.0, 20).add(controls.target)
      camera.zoom = 1.12
      camera.updateProjectionMatrix()
      render()
    },
    hideAttention:() => { focus=''; build(currentLayer) },
    focus:(id:string) => {
      cancelAnimationFrame(tween)
      if (!id && !focus) return
      focus = id
      highlight(undefined, true)
      const b = boxes.find(b => b.target===id)
      const top = b && id!=='rest' ? b.matrix.elements[13] : 0
      const side = id==='attention' ? -1.86 : id==='ffn' ? 1.86 : 0
      markerTarget.set(side, top, 1.2)
      if (!marker.visible) marker.position.copy(markerTarget)
      marker.visible = !!id
      const overview = id==='embed' || id==='final' || id==='head' || id==='rest'
      const y = overview || !id ? .55 : 0
      const from = controls.target.clone(), offset = new T.Vector3(overview || !id ? 6.5 : 4.0, overview || !id ? 3.45 : 2.4, 20)
      const initial = camera.zoom, zoom = overview || !id ? 1 : 1.16
      const startTime = performance.now()
      function animate(now:number){
        const t = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : Math.min(1, (now-startTime)/520)
        const k = 1-(1-t)**3
        controls.target.lerpVectors(from, new T.Vector3(0,y,0), k)
        camera.position.copy(controls.target).add(offset)
        camera.zoom = initial+(zoom-initial)*k
        camera.updateProjectionMatrix()
        render()
        if (t<1) tween = requestAnimationFrame(animate)
      }
      tween = requestAnimationFrame(animate)
    },
    reset:() => { cancelAnimationFrame(tween); clear(); controls.reset(); render() },
    destroy:() => {
      cancelAnimationFrame(loop)
      cancelAnimationFrame(tween)
      observer.disconnect()
      controls.dispose()
      arrows.forEach(a=>{ scene.remove(a); a.dispose() })
      plates.forEach(p=>{ scene.remove(p); p.geometry.dispose(); (p.material as T.Material).dispose() })
      mesh?.dispose()
      pulseMesh.dispose()
      pulseGeometry.dispose()
      pulseMaterial.dispose()
      marker.material.map?.dispose()
      marker.material.dispose()
      trail.forEach(s=>s.material.dispose())
      rings.forEach(r=>{ scene.remove(r.s); (r.s.material as T.Material).dispose() })
      flowTex.dispose()
      flow.geometry.dispose(); (flow.material as T.Material).dispose()
      flowGlow.geometry.dispose(); (flowGlow.material as T.Material).dispose()
      geometry.dispose()
      material.dispose()
      grid.geometry.dispose()
      gridMaterial.dispose()
      backdrop.dispose()
      bloom.dispose()
      composer.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      host.replaceChildren()
    }
  }
}
