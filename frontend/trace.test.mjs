import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {build} from './src/graph.ts'
import {recurrence,sparse} from './src/attention.ts'
import {trace,traceGraph,frame,fmt} from './src/trace.ts'
import {atTime} from './src/architecture.ts'
const c=JSON.parse(readFileSync('../models/qwen4-35b-a3b/model.json')).config

function check(data){
  const {terms,expected}=data
  assert.ok(Math.abs(terms.at(-1).sum-expected)<1e-12)
  for(const [i,x] of terms.entries()){
    assert.equal(x.before,i===0?0:terms[i-1].sum)
    assert.equal(x.sum,x.before+x.a*x.b)
  }
}
test('all 16 writes and four readouts reproduce the recurrent computation',()=>{
  for(let token=0;token<4;token++)for(const alpha of [0,.5,.8,1])for(const beta of [0,.3,.7,1]){
    const d=recurrence(token,alpha,beta)
    for(let col=0;col<4;col++){
      check(trace(d,{col}))
      for(let row=0;row<4;row++)check(trace(d,{row,col}))
    }
  }
})
test('QSA only traces retained positions, including the unfinished tail',()=>{
  for(let token=0;token<4;token++)for(let budget=1;budget<=4;budget++){
    const d=sparse(c,token,budget)
    for(let col=0;col<4;col++){
      const data=trace(d,{col})
      check(data)
      assert.deepEqual(data.terms.map(x=>x.name),d.visible.map(i=>'位置 '+(i+1)))
      assert.deepEqual(data.terms.map(x=>x.a),d.weights)
    }
  }
})
test('seeking restores operands, multiplication, addition and final write',()=>{
  const data=trace(sparse(c,2,4),{col:1})
  const graph=traceGraph(data,3)
  const durations=graph.stages.map(s=>s.duration)
  const {i,t}=atTime(durations,durations.reduce((a,b)=>a+b))
  const final=frame(data,i,t)
  assert.equal(final.labels.result,'写回  '+fmt(data.expected))
  assert.equal(frame(data,0,.8).added,true)
  assert.equal(frame(data,0,.55).multiply,true)
  assert.equal(frame(data,0,.55).added,false)
  assert.deepEqual(frame(data,0,0).paths,[0,0,0,0,0])
  assert.deepEqual(frame(data,i,t),final)
})
test('3D picking addresses each output and each writable state cell exactly once',()=>{
  for(const demo of [recurrence(3,.8,.7),sparse(c,3,2)]){
    const cells=build(c,demo.kind==='QSA'?3:0,3,false,demo).cells.filter(x=>x.target)
    assert.equal(cells.length,demo.kind==='QSA'?4:20)
    assert.equal(new Set(cells.map(x=>JSON.stringify(x.target))).size,cells.length)
    for(const item of cells)assert.ok(item.info.endsWith(trace(demo,item.target).expected.toFixed(4)))
  }
})
