import test from 'node:test'
import assert from 'node:assert/strict'
import {weights,tokens,tour} from './src/lesson.ts'

test('each causal query normalizes only its prefix',()=>{
  for(let q=0;q<32;q++)for(let i=0;i<tokens.length;i++){
    const row=weights(q,Math.floor(q/4),i)
    assert.ok(Math.abs(row.reduce((sum,w)=>sum+w)-1)<1e-10)
    assert.ok(row.slice(i+1).every(w=>w===0))
    assert.ok(row.slice(0,i+1).every(w=>w>0))
  }
})
test('tour visits both residuals and returns to overview',()=>{
  assert.deepEqual(tour.map(s=>s.target),['embed','input','norm1','attention','add1','norm2','ffn','add2','rest','final','head','head'])
  assert.equal(tour.filter(s=>s.layer===0).length,7)
})
