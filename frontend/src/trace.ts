import type {Demo} from './attention'
import type {build,Cell,Link,Point,Stage,Tag} from './graph'

export type Target={row?:number,col:number}
export type TraceKey='left'|'right'|'product'|'before'|'sum'|'result'
type Factors={name:string,left:string,right:string,a:number,b:number}
export const fmt=(x:number)=>Math.abs(x)<.00005?'0.0000':x.toFixed(4)

// Resolve terms from the same unrounded tensors as the lab.
export function trace(d:Demo,target:Target){
  const {row,col}=target
  let factors:Factors[]
  let formula:string,title:string,expected:number
  if(row!==undefined){
    if(d.kind!=='DeltaNet')throw Error('QSA 没有递推状态')
    title='状态 S['+(row+1)+', '+(col+1)+']'
    formula='α × S旧 + k × δ'
    expected=d.next[row][col]
    factors=[
      {name:'保留旧记忆',left:'保留率 α',right:'旧状态',a:d.retention,b:d.prev[row][col]},
      {name:'写入修正量',left:'键 k['+(row+1)+']',right:'修正 δ['+(col+1)+']',a:d.k[row],b:d.delta[col]}
    ]
  }else{
    expected=d.output[col]
    title='输出 o['+(col+1)+']'
    if(d.kind==='DeltaNet'){
      formula='Σ (qᵢ / √d) × Sᵢⱼ'
      factors=d.q.map((q,i)=>({name:'状态第 '+(i+1)+' 行',left:'查询 q / √d',right:'状态 S['+(i+1)+','+(col+1)+']',
        a:q/Math.sqrt(d.q.length),b:d.next[i][col]}))
    }else{
      formula='Σ wᵢ × Vᵢⱼ'
      factors=d.visible.map((p,i)=>({name:'位置 '+(p+1),left:'权重 w['+(p+1)+']',right:'值 V['+(p+1)+','+(col+1)+']',
        a:d.weights[i],b:d.values[i][col]}))
    }
  }
  let sum=0
  const terms=factors.map(f=>{
    const before=sum,product=f.a*f.b
    sum+=product
    return {...f,product,before,sum}
  })
  return {target,title,formula,expected,terms}
}
export type Trace=ReturnType<typeof trace>

// Subintervals of one multiply-add. Seeking reconstructs the entire frame.
export function frame(data:Trace,i:number,t:number){
  const term=data.terms[i]
  const last=i===data.terms.length-1
  const multiply=t>=.38,added=t>=.74
  const progress=(a:number,b:number)=>Math.max(0,Math.min(1,(t-a)/(b-a)))
  const labels:Record<TraceKey,string>={
    left:term.left+'  '+fmt(term.a),right:term.right+'  '+fmt(term.b),
    product:'×  '+(multiply?fmt(term.product):'乘积'),
    before:'前项和  '+fmt(term.before),
    sum:'＋  '+(added?fmt(term.sum):'累加'),
    result:(last?'写回  ':'暂存  ')+(t>=.94?fmt(term.sum):'…')
  }
  return {labels,added,multiply,paths:[progress(0,.38),progress(0,.38),progress(.38,.74),progress(.38,.74),progress(.74,.94)]}
}

export function traceGraph(data:Trace,layer:number):ReturnType<typeof build>{
  const cells:Cell[]=[],tags:Tag[]=[],links:Link[]=[]
  const port={} as Record<TraceKey,Point>
  function node(key:TraceKey,x:number,y:number,width:number,color:string,name:string,note:string){
    port[key]=[x,y,1.03]
    const part={name,note,layer}
    cells.push({part,pos:[x,y,0],size:[width,.5,1.58],color})
    tags.push({text:name,key,pos:[x,y+.85,0],style:'number '+key})
  }
  node('left',-3.12,-5,3.38,'#24cfae','左因子','来自当前项的第一个输入。')
  node('right',3.12,-5,3.38,'#9072f3','右因子','与左侧分量逐项配对。')
  node('product',0,-1.76,2.94,'#4fafff','乘积','两个输入相乘，产生本项的贡献。')
  node('before',-3.8,1.45,2.7,'#718aad','前项和','前面所有乘积之和，初值为零。')
  node('sum',.85,1.45,2.75,'#ffa94b','累加','把当前乘积加到前项和上。')
  node('result',.85,4.72,3.54,'#ffce70',data.title,'由最后一次累加得到目标值。')
  function pipe(a:TraceKey,b:TraceKey,color:string,...via:Point[]){
    links.push({points:[port[a],...via,port[b]],color,arrow:true,thin:false})
  }
  pipe('left','product','#61e7d4',[-3.12,-3.25,1.03],[0,-3.25,1.03])
  pipe('right','product','#b5a2ff',[3.12,-3.25,1.03],[0,-3.25,1.03])
  pipe('product','sum','#68bcff',[0,-.27,1.03],[.85,-.27,1.03])
  pipe('before','sum','#98b1db')
  pipe('sum','result','#ffc365')
  const stages:Stage[]=data.terms.map(term=>({
    part:{name:term.name,layer,note:term.left+' × '+term.right+'，再加上前项和 '+fmt(term.before)+'。'},
    caption:term.name,paths:links,duration:data.terms.length>4?2.65:4
  }))
  return {cells,tags,links,stages,offsets:new Map()}
}
