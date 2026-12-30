import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {build} from './src/graph.ts'
import {recurrence,update,sparse} from './src/attention.ts'
const c=JSON.parse(readFileSync('../models/qwen4-35b-a3b/model.json')).config

test('a known key changes just its own row after decay',()=>{
  const d=update([[2,4],[6,8]],[1,0],[5,6],[0,1],.5,.5)
  assert.deepEqual(d.guess,[1,2])
  assert.deepEqual(d.delta,[2,2])
  assert.deepEqual(d.next,[[3,4],[3,4]])
  assert.deepEqual(d.output,[3/Math.sqrt(2),4/Math.sqrt(2)])
})
test('retention and write extremes work independently',()=>{
  const hold=recurrence(3,1,0)
  assert.deepEqual(hold.next,hold.prev)
  assert.ok(recurrence(3,0,0).next.flat().every(x=>x===0))
  assert.ok(recurrence(0,.8,.7).prev.flat().every(x=>x===0))
  for(let i=1;i<4;i++)assert.deepEqual(recurrence(i,0,1).prev,recurrence(i-1,.8,.7).next)
})
test('incomplete tail is visible outside the budget and has no group score',()=>{
  const d=sparse(c,2,1)
  assert.equal(d.visible.length,7)
  assert.deepEqual(d.visible.slice(-3),[16,17,18])
  assert.equal(d.groups.at(-1).score,null)
  assert.equal(sparse(c,3,1).visible.length,4)
})
test('only causal top groups and the tail get normalized weights',()=>{
  for(let i=0;i<4;i++)for(let budget=1;budget<=4;budget++){
    const d=sparse(c,i,budget)
    const eligible=d.groups.filter(g=>!g.tail)
    assert.equal(eligible.filter(g=>g.keep).length,budget)
    for(const g of eligible.filter(g=>g.keep))assert.ok(eligible.every(x=>x.keep||x.score<=g.score))
    assert.equal(new Set(d.visible).size,budget*4+d.count%4)
    assert.ok(d.visible.every(p=>p<d.count))
    assert.ok(Math.abs(d.weights.reduce((a,b)=>a+b)-1)<1e-10)
  }
})
test('each lab step has a continuous track, selectable geometry and numerical tooltips',()=>{
  for(const d of [recurrence(2,.8,.7),sparse(c,2,2),sparse(c,3,1)]){
    const layer=c.schedule.indexOf(d.kind)
    assert.equal(build(c,layer,d.token).stages[2].part.inspect,d.kind)
    const {stages,cells}=build(c,layer,d.token,false,d)
    assert.equal(stages.length,5)
    for(const [i,s] of stages.entries()){
      assert.ok(cells.some(x=>x.part===s.part&&x.info))
      assert.ok(s.paths.every(p=>p.points.flat().every(Number.isFinite)))
      if(i)assert.deepEqual(stages[i-1].paths[0].points.at(-1),s.paths[0].points[0])
    }
  }
})
