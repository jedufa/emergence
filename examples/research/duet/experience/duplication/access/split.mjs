// Independent implementation for the stronger memory-output criterion.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
const read = p => readFileSync(new URL('../../'+p, import.meta.url), 'utf8')
const sha = s => createHash('sha256').update(s).digest('hex')

function splitStudy(read,grid) {
  function check(v,msg) { if (!v) throw Error(msg) }
  const main=grid.join('/')==='1/16/31'
  const {sign,abs}=Math
  const path='origin_link/independent/data/'
  const ref=read('duplication/access/origins.csv').trimEnd().split('\n').slice(1)
  const probes=[]
  for(let i=0;i<729;i++) probes.push(Array.from({length:6},(_,j)=>grid[Math.floor(i/3**j)%3]))
  // Inputs are indexed newest first. The index modulo nine fixes the latest two.
  const signals=new Map()
  function signal(v) {
    const key=v.join(',')
    let c=signals.get(key)
    if(c) return c
    const response=new Int8Array(729)
    let id='',dir=0,constant=true
    for(let i=0;i<729;i++) {
      let x=0
      for(let j=0;j<6;j++) x+=v[j]*probes[i][j]
      check(abs(x)<=992,'unbounded')
      const s=sign(x)
      response[i]=s
      if(s && !dir) dir=s
      if(s!==response[0]) constant=false
      id+=String(1+s*dir)
    }
    c={id:constant?'':id,response,v}
    signals.set(key,c)
    return c
  }
  function vector(row,old) {
    const v=[sign(row[0]),0,0,0,0,0]
    for(let i=1;i<row.length;i++) if(row[i])
      for(let j=1;j<6;j++) v[j]+=sign(row[i])*old[i-1].v[j-1]
    return v
  }
  const sum=(x,y,w=1)=>x.map((a,i)=>a+w*y[i])
  const empty=()=>[0,0,0,0,0]
  const weights=new Map()
  function enumerate(length) {
    if(weights.has(length)) return weights.get(length)
    const lists=Array.from({length:length+1},()=>[])
    for(let k=0;k<3**length;k++) {
      const row=Array.from({length},(_,i)=>Math.floor(k/3**i)%3-1)
      lists[row.filter(x=>x).length].push(row)
    }
    weights.set(length,lists)
    return lists
  }
  let explicit=0
  function direct(rows,history) {
    let v=rows.map(()=>0)
    for (let h=5;h>=0;h--) {
      v=rows.map(row=>{
        let x=sign(row[0])*history[h]
        for(let i=1;i<row.length;i++) x+=sign(row[i])*v[i-1]
        return Math.max(-1023,Math.min(x,1023))
      })
    }
    return v.map(sign)
  }
  const cache=new Map(), samples={}
  function assay(rows,seed,expression) {
    const key=rows.map(x=>x.join('')).join('/')
    if(cache.has(key)) return cache.get(key)
    const n=rows.length, old=[]
    for(const row of rows) old.push(signal(vector(row,old)))
    const prior=new Set(old.map(x=>x.id))
    const group=new Int16Array(729)
    for(let i=0;i<729;i++) {
      for(const x of old) group[i]=group[i]*3+1+x.response[i]
    }
    // Within each equality class it suffices to compare every item to its first.
    const all=[], older=[]
    for(let i=0;i<729;i++) {
      const g=group[i]
      const b=g*9+i%9
      if(all[g]===undefined) all[g]=i
      if(older[b]===undefined) older[b]=i
    }
    const seen=new Map()
    const pattern=w=>{
      const c=signal(vector(w,old))
      if(!c.id || prior.has(c.id)) return [0,0,0,0]
      if(seen.has(c.id)) return seen.get(c.id)
      let any=0,deep=0,third=0
      const vals=c.response
      for(let i=0;i<729;i++) {
        const g=group[i]
        if(vals[all[g]]!==vals[i]) any=1
        if(vals[older[g*9+i%9]]!==vals[i]) deep=1
        // Lower trits are A,B. Their tie corresponds to 0,4,8.
        if((i%9)%4===0) {
          const start=i-(Math.floor(i/9)%3)*9
          for(let j=start;j<i;j+=9)
            if(group[j]===g && vals[j]!==vals[i]) third=1
        }
        if(third) break
      }
      check(third<=deep && deep<=any,'nested splits')
      const result=[any,deep,third,1]
      seen.set(c.id,result)
      return result
    }
    const evaluated=new Map()
    function edit(start) {
      const key=start.join(',')
      if(evaluated.has(key)) return evaluated.get(key)
      let rate=empty()
      for(let i=0;i<=n;i++) for(const d of [-1,1]) {
        const w=start.slice()
        w[i]+=d
        const score=pattern(w)
        rate=sum(rate,[...score,0],1/(2*n+2))
      }
      rate[4]=pattern(start)[0]
      evaluated.set(key,rate)
      return rate
    }
    const blank=Array(n+1).fill(0)
    const out=[edit(blank),empty(),empty(),empty()]
    const bySize=new Map()
    for(let t=0;t<n;t++) {
      const w=blank.slice(),pos=[]
      rows[t].forEach((value,k)=>{if(value) {w[k]=value;pos.push(k)}})
      const copy=edit(w)
      check(!copy[4] && !out[0][4],'twin readout')
      out[1]=sum(out[1],copy,1/n)
      for(let k=0;k<2**pos.length;k++) {
        const r=blank.slice()
        pos.forEach((j,b)=>{r[j]=k&(1<<b)?1:-1})
        out[2]=sum(out[2],edit(r),1/(n*2**pos.length))
      }
      if(!bySize.has(pos.length)) {
        const assignments=enumerate(n+1)[pos.length]
        let mix=empty()
        for(const candidate of assignments) mix=sum(mix,edit(candidate),1/assignments.length)
        bySize.set(pos.length,mix)
      }
      out[3]=sum(out[3],bySize.get(pos.length),1/n)
      if(main && t===0 && cache.size%250===0) {
        for(const start of [blank,w]) for(let h=0;h<=n;h++) for(const d of [-1,1]) {
          const trial=start.slice()
          trial[h]+=d
          const c=signal(vector(trial,old))
          const graph=[...rows,trial]
          for(let q=0;q<729;q+=13) {
            const signs=direct(graph,probes[q])
            check(old.every((o,k)=>signs[k]===o.response[q]) && signs[n]===c.response[q],'recurrence')
            explicit++
          }
        }
      }
      if(main && (!samples.blank || !samples.copy)) {
        for(const [arm,start] of [['blank',blank],['copy',w]]) {
          if(samples[arm] || !edit(start)[2]) continue
          outer:for(let h=0;h<=n;h++) for(const d of [-1,1]) {
            const trial=start.slice()
            trial[h]+=d
            if(!pattern(trial)[2]) continue
            for(let i=0;i<729;i++) if((i%9)%4===0) {
              for(let j=i+9;j<729 && Math.floor(j/27)===Math.floor(i/27);j+=9) {
                if(group[i]!==group[j]) continue
                const values=[probes[i],probes[j]].map(hist=>direct([...rows,trial],hist))
                if(values[0][n]===values[1][n]) continue
                check(values[0].slice(0,n).join()===values[1].slice(0,n).join(),'witness')
                samples[arm]={seed,expression,rows,template:arm==='copy'?t:null,start,trial,
                  histories:[probes[i],probes[j]],values}
                break outer
              }
            }
          }
        }
      }
    }
    cache.set(key,out)
    return out
  }
  const arms=['blank','copy','signs','positions']
  const totals=new Map()
  for(let i=1;i<=8;i++) {
    const lines=read(path+'graphs_0'+i+'.csv').trimEnd().split('\n')
    for(const line of lines.slice(1)) {
      const [seed,phase,width,count,code]=line.split(',')
      if(phase!=='source'||width==='0'||width==='6') continue
      const rows=[]
      let p=0
      const value=()=>sign('fedcba0123456'.indexOf(code[p++])-6)
      for(let j=0;j<+width;j++) {
        const row=[value()]
        p+=7
        for(let h=0;h<j;h++) row.push(value())
        rows.push(row)
      }
      check(p===code.length,'graph structure')
      const histogram=assay(rows,seed,code)
      if(!totals.has(seed)) totals.set(seed,{n:0,arms:arms.map(empty)})
      const v=totals.get(seed)
      v.n+=+count
      histogram.forEach((s,j)=>{v.arms[j]=sum(v.arms[j],s,+count)})
    }
  }
  const metrics=['any','older','thirdTie','weak','motorOnly']
  const panel=[['seed','eligible',...arms.flatMap(x=>metrics.map(m=>x+'_'+m))]]
  for(const row of ref) {
    const cols=row.split(',')
    const v=totals.get(cols[0])
    check(v.n===+cols[5],'count')
    const values=v.arms.map(a=>a.map(x=>Number((x/v.n).toFixed(12))))
    if(main) for(let j=0;j<3;j++)
      check(abs(values[j][3]-Number(cols[6+4*j]))<1e-10,'old endpoint')
    panel.push([cols[0],v.n,...values.flat()])
  }
  check(panel.length===210 && cache.size===3785,'coverage')
  const report=[['grid','metric','control','copyMean','controlMean','wins','losses','ties']]
  for(const [m,name] of metrics.entries()) for(const control of [0,2,3]) {
    let wins=0,losses=0,s=0,b=0
    for(const row of panel.slice(1)) {
      const x=row[7+m], y=row[2+control*5+m]
      s+=x; b+=y
      wins+=Number(x-y>1e-10); losses+=Number(y-x>1e-10)
    }
    report.push([grid.join('/'),name,arms[control],(s/209).toFixed(10),(b/209).toFixed(10),
      wins,losses,209-wins-losses])
  }
  const render=t=>t.map(row=>row.join(',')).join('\n')+'\n'
  return {panel:render(panel),report:render(report),samples,explicit}
}

function evaluate(read,sha,grid) {
  const local = p => read('duplication/access/'+p)
  const inputs=JSON.parse(local('inputs.json'))
  for (const [p,digest] of Object.entries(inputs)) {
    if (sha(read(p))!==digest) throw Error('different input '+p)
  }
  const output=splitStudy(read,grid)
  const key=grid.join('_')
  const files={['panel_'+key+'.csv']:output.panel,['tests_'+key+'.csv']:output.report}
  if (output.explicit) files['witnesses.json']=JSON.stringify({cases:output.samples,
    checkedHistories:output.explicit},null,2)+'\n'
  for(const [name,value] of Object.entries(files))
    if (local(name)!==value) throw Error('different result '+name)
  return [grid,output.explicit]
}

for(const grid of [[1,16,31],[20,21,22],[1,2,31]])
  console.log(evaluate(read,sha,grid))
