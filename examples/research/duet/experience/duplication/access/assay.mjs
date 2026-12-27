// Deterministic expressed-graph assay. Run with Node.js as shown in README.md.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'

const read = p => readFileSync(new URL('../../'+p, import.meta.url), 'utf8')
const sha = s => createHash('sha256').update(s).digest('hex')

function study(read, grid=[1,16,31]) {
  const check = (v, msg) => { if (!v) throw Error(msg) }
  const get = name => read('origin_link/independent/data/' + name)
  const csv = text => {
    const [header,...lines] = text.trimEnd().split('\n')
    const keys = header.split(',')
    return lines.map(line => {
      const row = line.split(',')
      check(row.length === keys.length, 'column count')
      return Object.fromEntries(keys.map((k,i)=>[k,row[i]]))
    })
  }
  const origins = new Map(csv(get('origins.csv')).map(o=>[o.seed,o]))
  const states = csv(get('states.csv'))
  check(origins.size===1024 && states.length===219, 'roster')
  const sources = new Map()
  for (const q of states) {
    check(+q.living===+origins.get(q.seed)[q.boundary==='source'?'alive57600':'alive72000'], 'headcount')
    sources.set(q.seed+'/'+q.boundary, {n:+q.living, rows:[], unique:new Set()})
  }
  for(let i=1;i<=8;i++) {
    for(const g of csv(get('graphs_0'+i+'.csv'))) {
      const q = sources.get(g.seed+'/'+g.boundary)
      check(q && !q.unique.has(g.expression) && +g.copies>0, 'graph identity')
      q.unique.add(g.expression)
      q.rows.push(g)
    }
  }
  const balances = []
  function extend(hist) {
    if (hist.length===6) balances.push(hist)
    else for (const x of grid) extend([...hist,x])
  }
  extend([])
  check(balances.length===729 && new Set(grid).size===3 &&
        grid.every(x=>Number.isInteger(x)&&x>=1&&x<=31), 'balance grid')
  const {sign,abs} = Math
  const responses = new Map(), codes = new Map(), deep = new Set()
  // coefficient 0 multiplies the newest balance
  const signal = v => {
    const key = v.join(',')
    if (responses.has(key)) return responses.get(key)
    let code='', dir=0, first=0, group=0, changed=false, sensitive=false
    for (let i=0;i<729;i++) {
      const a = balances[i]
      let y=0
      for (let j=0;j<v.length;j++) y+=v[j]*a[j]
      check(abs(y)<=992, 'clipping')
      const s=sign(y)
      if (i===0) first=s
      if (s!==first) changed=true
      if (i%81===0) group=s
      if (s!==group) sensitive=true
      if (s && !dir) dir=s
      code+=String(1+s*dir)
    }
    if (!codes.has(code)) codes.set(code,codes.size+1)
    const id = changed ? codes.get(code) : 0
    if (sensitive) deep.add(id)
    responses.set(key,id)
    return id
  }
  const project = (weights,prev) => {
    const out = [sign(weights[0])]
    for(let i=1;i<weights.length;i++) if (weights[i]) {
      const v = prev[i-1]
      for(let j=0;j<v.length;j++) out[j+1]=(out[j+1]||0)+sign(weights[i])*v[j]
    }
    while(out.length>1 && !out.at(-1)) out.pop()
    return out.map(x=>x||0)
  }
  function parse(g) {
    const n=+g.width
    check(n>=0 && n<=6 && Number.isInteger(n),'width')
    const str=g.expression
    check(n ? str.length===n*8+n*(n-1)/2 && /^[fedcba0-6]+$/.test(str) : str==='.', 'packed sums')
    const take = k => sign('fedcba0123456'.indexOf(str[k])-6)
    let k=0
    const rows=[]
    for(let i=0;i<n;i++) {
      const row=[take(k)]
      k+=8  // skip the seven motor coefficients
      for(let j=0;j<i;j++) row.push(take(k++))
      rows.push(row)
    }
    return rows
  }
  let explicit=0
  function crosscheck(rows,prev) {
    for (const seq of balances) {
      let state=rows.map(()=>0)
      for (let t=5;t>=0;t--) {
        state=rows.map(row=>{
          let x=row[0]*seq[t]
          for(let j=1;j<row.length;j++) x+=row[j]*state[j-1]
          return Math.max(-1023,Math.min(x,1023))
        })
      }
      for(let i=0;i<rows.length;i++)
        check(state[i]===prev[i].reduce((s,c,j)=>s+c*seq[j],0),'direct recurrence')
      explicit++
    }
  }
  const cache=new Map()
  const zero=()=>[0,0,0,0]
  const add=(a,b,w)=>{for(let i=0;i<a.length;i++) a[i]+=b[i]*w}
  function assay(rows) {
    const n=rows.length
    const key=rows.map(r=>r.join(':')).join(';')
    if(cache.has(key)) return cache.get(key)
    const prev=[]
    for(const row of rows) prev.push(project(row,prev))
    const old = new Set([0,...prev.map(signal)])
    if (cache.size<5 || cache.size%500===0) crosscheck(rows,prev)
    const base=Array(n+1).fill(0)
    const known=new Map()
    const edits = weights => {
      const k=weights.join(',')
      if (known.has(k)) return known.get(k)
      const now=project(weights,prev)
      const ready=Number(!old.has(signal(now)))
      const distinct=new Set()
      let fresh=0, lag=0
      for(let i=0;i<=n;i++) for(const d of [-1,1]) {
        const w=weights.slice()
        w[i]+=d
        const id=signal(project(w,prev))
        if (old.has(id)) continue
        fresh++
        lag+=Number(deep.has(id))
        distinct.add(id)
      }
      const result=[fresh/(2*n+2),distinct.size,lag/(2*n+2),ready]
      known.set(k,result)
      return result
    }
    const result=[edits(base),zero(),zero()]
    for(let i=0;i<n;i++) {
      const w=base.slice(), support=[]
      rows[i].forEach((v,j)=>{if(v) {support.push(j);w[j]=v}})
      const copy=edits(w)
      check(!copy[3] && project(w,prev).join(',')===prev[i].join(','),'copy not a twin')
      add(result[1],copy,1/n)
      for(let mask=0;mask<2**support.length;mask++) {
        const random=base.slice()
        support.forEach((j,k)=>{random[j]=mask>>k&1 ? 1:-1})
        add(result[2],edits(random),1/(n*2**support.length))
      }
    }
    cache.set(key,result)
    return result
  }
  const arms=['blank','copy','random'], outcomes=['fraction','classes','older','outputOnly']
  const names=arms.flatMap(arm=>outcomes.map(k=>arm+'_'+k))
  const table=[['seed','survived','living','zero','cap','eligible',...names]]
  for (const [k,q] of sources) {
    const [seed,phase]=k.split('/')
    const o=origins.get(seed)
    let living=0, zeroN=0, cap=0, width=0, eligible=0
    const total=arms.map(zero)
    for (const g of q.rows) {
      const rows=parse(g), n=rows.length, count=+g.copies
      width+=n*count
      living+=count
      if (!n) zeroN+=count
      else if(n===6) cap+=count
      else if(phase==='source') {
        eligible+=count
        assay(rows).forEach((a,i)=>add(total[i],a,count))
      }
    }
    check(living===q.n,'census size')
    if (phase!=='source') continue
    check(abs(width/living-Number(o.width))<1e-8 && abs(cap/living-Number(o.cap))<1e-8 &&
          abs(zeroN/living-Number(o.empty))<1e-8,'census width')
    table.push([seed,Number(+o.alive72000>0),living,zeroN,cap,eligible,
                ...total.flat().map(x=>eligible?Number((x/eligible).toFixed(12)):'')])
  }
  check(table.length===210,'source populations')
  const metrics=[['group','origins','metric','comparator','copyMean','otherMean','wins','losses','ties']]
  const pop=table.slice(1)
  for(const name of ['all','survived','lost']) {
    const group=pop.filter(r=>r[5] && (name==='all'||r[1]===Number(name==='survived')))
    for (const [j,metric] of outcomes.entries()) for(const m of [0,2]) {
      const x=group.map(r=>r[6+4+j]),y=group.map(r=>r[6+4*m+j])
      const win=x.filter((v,i)=>v-y[i]>1e-10).length,loss=x.filter((v,i)=>v-y[i]<-1e-10).length
      const avg=a=>Number((a.reduce((s,v)=>s+v,0)/a.length).toFixed(10))
      metrics.push([name,group.length,metric,arms[m],avg(x),avg(y),win,loss,x.length-win-loss])
    }
  }
  const totals=table[0].slice(2,6).map((_,i)=>pop.reduce((s,r)=>s+r[i+2],0))
  const render=t=>t.map(row=>row.join(',')).join('\n')+'\n'
  const counts={grid,origins:pop.length,noEligible:pop.filter(r=>!r[5]).length,
    living:totals[0],zero:totals[1],cap:totals[2],eligible:totals[3],wirings:cache.size,
    explicitSequences:explicit,coefficients:responses.size}
  return {'origins.csv':render(table),'comparisons.csv':render(metrics),
          'counts.json':JSON.stringify(counts,null,2)+'\n'}
}

function verify(read,sha) {
  const local = p => read('duplication/access/'+p)
  for(const [name,hash] of Object.entries(JSON.parse(local('inputs.json')))) {
    if (sha(read(name))!==hash) throw Error('different input '+name)
  }
  const results=study(read)
  for(const [name,expected] of Object.entries(results)) {
    if (local(name)!==expected) throw Error('different result '+name)
  }
  return results['counts.json']
}
console.log(verify(read,sha))
