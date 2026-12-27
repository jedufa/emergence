// Standalone structural assays. The artificial phases are not recovered pedigrees.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
const read = p => readFileSync(new URL('../../'+p, import.meta.url), 'utf8')
const sha = s => createHash('sha256').update(s).digest('hex')

function families(read,sha) {
  const local=p=>read('duplication/access/'+p)
  for(const [name,digest] of Object.entries(JSON.parse(local('inputs.json'))))
    if (sha(read(name))!==digest) throw Error('different input '+name)
  const path='origin_link/independent/data/'
  const pops=new Map()
  for(let i=1;i<=8;i++) {
    for(const line of read(path+'graphs_0'+i+'.csv').trimEnd().split('\n').slice(1)) {
      const [seed,phase,width,count,code]=line.split(',')
      if (+width>5) continue
      const key=phase+'/'+seed
      if(!pops.has(key)) pops.set(key,{seed:+seed,phase,items:[]})
      const g={n:+width,code}
      for(let j=0;j<+count;j++) pops.get(key).items.push(g)
    }
  }
  if(pops.size!==219) throw Error('origins')
  for(const p of pops.values()) {
    p.items.sort((a,b)=>a.n-b.n||(a.code===b.code?0:a.code<b.code?-1:1))
  }
  return [...pops.values()].sort((a,b)=>a.phase===b.phase?a.seed-b.seed:a.phase==='source'?-1:1)
}

function crosses(pops,grid,allocation) {
  const {sign,abs,trunc}=Math
  const assert = (ok,msg)=>{if(!ok) throw Error(msg)}
  const clip=x=>x>1023?1023:x< -1023?-1023:x
  const allele=x=>x>3?3:x< -3?-3:x
  const uneven=v=>v.some(a=>a!==v[0])
  const shift=v=>v.map(a=>trunc(a/2))
  const plus=(x,y)=>x.map((a,i)=>a+(y?.[i]??0))
  const minus=(x,y)=>x.map((a,i)=>a-y[i])
  function rng(seed) {
    let v=seed|0
    assert(v!==0,'xorshift')
    return n=>{
      v^=v<<13;v^=v>>>17;v^=v<<5
      return Math.floor((v>>>0)*n/4294967296)
    }
  }
  function unpack(item) {
    const {n,code}=item
    let pos=0
    const next=()=>'fedcba0123456'.indexOf(code[pos++])-6
    const inputs=[],motors=[]
    for(let i=0;i<n;i++) {
      const x=next()
      motors.push(Array.from({length:7},next))
      inputs.push([x,...Array.from({length:i},next)])
    }
    assert(n===0||pos===code.length,'code')
    const first=s=>allocation==='balanced'?trunc(s/2):Math.max(-3,s-3)
    const cut=matrix=>[matrix.map(v=>v.map(first)),matrix.map(v=>v.map(x=>x-first(x)))]
    return {inputs,motors,links:cut(inputs),outputs:cut(motors)}
  }
  function make(rows) {
    const prev=[], signs=new Uint16Array(729)
    function values(w) {
      const result=new Int16Array(729)
      for(let i=0;i<729;i++) {
        const h=Math.floor(i/3)
        let x=w[0]*grid[i%3]
        for(let j=1;j<w.length;j++) x+=w[j]*prev[j-1][h]
        result[i]=clip(x)
      }
      return result
    }
    for(const row of rows) {
      const u=values(row)
      prev.push(u)
      for(let i=0;i<729;i++) signs[i]=signs[i]*3+1+sign(u[i])
    }
    const group=new Int16Array(243).fill(-1)
    const before=new Uint16Array(729)
    for(let i=0;i<729;i++) {
      const k=signs[i]
      if(group[k]<0) group[k]=i
      before[i]=group[k]
    }
    const memo=new Map()
    const signal=w=>{
      const key=w.join(',')
      if(memo.has(key)) return memo.get(key)
      const row=values(w)
      let split=false
      for(let i=0;i<729;i++) if(sign(row[i])!==sign(row[before[i]])) {split=true;break}
      const item={row,split}
      memo.set(key,item)
      return item
    }
    return {prev,signal}
  }
  const metrics=['storedChange','relativeChange','transferDeleted','correctionDeleted',
                 'storedAlready','relativeAlready','storedNew','relativeNew']
  const result=[]
  let details=null
  for(const {seed,phase,items} of pops) {
    const pick=rng(seed^(phase==='source'?0x13572468:0x24681357))
    const lower=items.findIndex(x=>x.n>0)
    const stops=[0,...[1,2,3,4,5].map(n=>items.filter(x=>x.n<=n).length)]
    const networks=new Map(), answers=new Map()
    const totals=metrics.map(()=>0)
    let self=0,empty=0,eligible=0,checks=0
    function diagnose(rows,source,t,stored,template,out,number) {
      // Only a new sign can distinguish histories whose old signs coincide.
      const id=rows.map(r=>r.join('')).join('/')
      const cacheKey=id+'|'+t+'|'+stored.join(',')+'|'+(uneven(template)?'*':template[0])
      if(number%67!==0 && answers.has(cacheKey)) return answers.get(cacheKey)
      if(!networks.has(id)) networks.set(id,make(rows))
      const {prev,signal}=networks.get(id)
      const active=uneven(template)
      const current=rows[t].concat(Array(rows.length-t-1).fill(0))
      const n=rows.length
      const a=signal(stored),b=signal(current),old=prev[t]
      assert(b.row.every((x,j)=>x===old[j]) && !b.split,'relative equality')
      const removed=active && old.some(x=>x!==0)
      const altered=active && a.row.some((x,i)=>sign(x)!==sign(old[i]))
      function newExposure(w,f) {
        if(active && f.split) return 0
        let hits=0
        if(active) {
          for(let j=0;j<=n;j++) for(const d of [-1,1]) {
            const changed=w.slice()
            changed[j]=sign(w[j]+d)
            hits+=Number(signal(changed).split)
          }
        } else if(f.split) {
          for(let j=0;j<7;j++) for(const d of [-1,1])
            hits+=Number(allele(template[j]+d)!==template[j])
        }
        return hits/(2*n+16)
      }
      if(number%67===0) {
        // Compute all seven channel sums rather than only testing the sign change.
        for(let h=0;h<729;h+=29) {
          const ref=Array(7).fill(0)
          for(let j=0;j<n;j++) for(let k=0;k<7;k++) ref[k]+=sign(prev[j][h])*out[j][k]
          const u=sign(old[h])
          for (const [twin,isStored] of [[a,true],[b,false]]) {
            const v=sign(twin.row[h])
            const physical=ref.map((x,k)=>x-u*out[t][k]+u*(out[t][k]-template[k])+v*template[k])
            const relative=ref.map((x,k)=>x+template[k]*(v-u))
            const deleted=ref.map((x,k)=>x-u*template[k])
            assert(physical.every((x,k)=>x===relative[k]),'correction mismatch')
            assert(uneven(minus(physical,ref))===(isStored && active && u!==v),'full contrasts')
            assert(uneven(minus(deleted,ref))===(u!==0&&active),'deletion')
            if(!isStored) assert(physical.every((x,k)=>x===ref[k]),'relative changed')
            checks++
          }
        }
      }
      if(!details && removed && altered) {
        const h=a.row.findIndex((x,i)=>sign(x)!==sign(old[i]))
        details={seed,phase,source,rows,anchor:t,stored,current,template,
          history:Array.from({length:6},(_,j)=>grid[Math.floor(h/3**j)%3]),
          oldSign:sign(old[h]),storedSign:sign(a.row[h])}
      }
      const z=[+altered,0,+removed,0,Number(active&&a.split),0,newExposure(stored,a),newExposure(current,b)]
      answers.set(cacheKey,z)
      return z
    }
    for(let draw=0;draw<128;draw++) {
      const a=lower+pick(items.length-lower), n=items[a].n
      const k=pick(n), b=pick(stops[n])
      self+=Number(a===b)
      empty+=Number(!items[b].n)
      const A=unpack(items[a]), B=unpack(items[b])
      const donor=A.inputs.map(x=>x.map(sign))
      const stored=donor[k].concat(Array(n-k-1).fill(0))
      const transfer=shift(A.motors[k])
      eligible+=Number(uneven(transfer))
      for(const side of [0,1]) {
        const remainder=minus(A.outputs[side][k],transfer)
        assert([...remainder,...transfer].every(x=>abs(x)<=3),'allele overflow')
        assert(plus(plus(remainder,A.outputs[1-side][k]),transfer)
          .every((x,j)=>x===A.motors[k][j]),'original vote')
        for(const other of [0,1]) {
          const rows=A.links[side].map((x,i)=>plus(x,B.links[other][i]).map(sign))
          const out=A.outputs[side].map((x,i)=>plus(x,B.outputs[other][i]))
          assert(plus(remainder,B.outputs[other][k]).every((x,j)=>x===out[k][j]-transfer[j]),
                 'physical inheritance')
          const source=[items[a].code,items[b].code,side,other]
          const z=diagnose(rows,source,k,stored,transfer,out,4*draw+2*side+other)
          z.forEach((v,i)=>{totals[i]+=v})
        }
      }
    }
    result.push([phase,seed,self,empty,eligible,checks,...totals.map(v=>Number((v/512).toFixed(12)))])
  }
  return {result,metrics,details}
}

function formatCross(data) {
  const csv=t=>t.map(r=>r.join(',')).join('\n')+'\n'
  const keys=['phase','seed','same','emptyPartner','contrast','fullChecks',...data.metrics]
  const panel=[keys,...data.result]
  const totals=[['phase','populations','draws','cases',...keys.slice(2)]]
  for(const phase of ['source','end']) {
    const rows=data.result.filter(r=>r[0]===phase)
    if(rows.length!==(phase==='source'?209:10)) throw Error('missing histories')
    const sums=keys.slice(2).map((_,i)=>rows.reduce((s,r)=>s+r[i+2],0))
    totals.push([phase,rows.length,128*rows.length,512*rows.length,...sums.slice(0,4),
      ...sums.slice(4).map(n=>(n/rows.length).toFixed(12))])
  }
  return {'csv':csv(panel),'summary.csv':csv(totals),'json':JSON.stringify(data.details,null,2)+'\n'}
}

function verifyCross(read,sha) {
  const pops=families(read,sha)
  for(const grid of [[1,16,31],[100,500,900]]) {
    for(const allocation of ['balanced','extreme']) {
      const results=formatCross(crosses(pops,grid,allocation))
      const base='duplication/access/cross_'+grid.join('_')+'_'+allocation
      for(const [suffix,body] of Object.entries(results)) {
        const name=base+(suffix==='summary.csv'?'_':'.')+suffix
        if(read(name)!==body) throw Error('different '+name)
      }
    }
  }
  return 'Verified all four crossover diagnostics'
}
console.log(verifyCross(read,sha))
