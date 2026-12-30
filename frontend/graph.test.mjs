import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {build} from './src/graph.ts'
import {atTime,route} from './src/architecture.ts'

const models=Object.fromEntries(readdirSync('../models',{withFileTypes:true}).filter(d=>d.isDirectory()).map(d=>[d.name,JSON.parse(readFileSync('../models/'+d.name+'/model.json')).config]))
function validate(graph){
  const {stages,links,cells}=graph
  assert.ok(cells.length>0)
  let prev
  for(const stage of stages){
    const main=stage.paths[0].points
    if(prev)assert.deepEqual(main[0],prev)
    prev=main.at(-1)
    for(const l of stage.paths)assert.ok(links.includes(l))
  }
  for(const l of links)assert.ok(l.points.flat().every(Number.isFinite))
  for(const cell of cells)assert.ok(cell.size.every(x=>x>0)&&cell.pos.every(Number.isFinite))
}
for(const [id,c] of Object.entries(models))test(id+' has continuous main paths',()=>{
  validate(build(c,-1,3))
  for(let j=0;j<c.num_hidden_layers;j++)validate(build(c,j,3))
})
test('tutorial spans 12 continuous steps and synchronized residuals',()=>{
  const g=build(models['qwen3-8b'],0,3,true)
  validate(g)
  assert.equal(g.stages.length,12)
  for(const i of [2,5]){
    const part=g.stages.slice(i,i+3)
    assert.ok(part.every(s=>s.paths[1]===part[0].paths[1]))
    assert.equal(part.reduce((a,s)=>a+g.offsets.get(s)[1],0),1)
  }
})
test('model-specific topology',()=>{
  assert.ok(build(models['glm-54'],-1,3).stages.some(x=>x.caption.includes('循环返回')))
  assert.ok(build(models['deepseek-v41-flash'],-1,3).stages.some(x=>x.part.name==='全局 KV'))
  assert.equal(build(models['qwen4-35b-a3b'],3,3).stages[2].part.name,'QSA')
  assert.equal(build(models['qwen4-35b-a3b'],2,3).stages[2].part.name,'DeltaNet')
  assert.equal(build(models['qwen4-35b-a3b'],3,3).stages[5].paths.length,13)
})
test('scrub endpoints and token-dependent top k',()=>{
  assert.deepEqual(atTime([1,2],3),{i:1,t:1})
  assert.deepEqual(atTime([1,2],1),{i:1,t:0})
  assert.notDeepEqual(route(256,8,0),route(256,8,3))
})
test('overview carries four residual streams across the Qwen4 cycle',()=>{
  const g=build(models['qwen4-35b-a3b'],-1,3)
  const steps=g.stages.slice(1,-1)
  const bypasses=steps[0].paths.slice(-4)
  assert.equal(new Set(bypasses).size,4)
  let elapsed=0
  for(const s of steps){
    assert.ok(bypasses.every(link=>s.paths.includes(link)))
    const [start,duration]=g.offsets.get(s)
    assert.ok(Math.abs(elapsed-start)<1e-8)
    elapsed+=duration
  }
  assert.ok(Math.abs(elapsed-1)<1e-8)
})
