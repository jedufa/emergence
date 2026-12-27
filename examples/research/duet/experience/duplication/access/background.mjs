// Stress a precise property of the score contribution, not the distribution of matings.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
const read = p => readFileSync(new URL('../../'+p, import.meta.url), 'utf8')
const sha = s => createHash('sha256').update(s).digest('hex')

function stress(read, grid) {
  function check(v,msg) {if(!v) throw Error(msg)}
  const {sign,abs,trunc}=Math
  const clamp=x=>Math.max(-1023,Math.min(x,1023))
  const moved=s=>trunc(s/2)
  const directions=[-1,1]
  function contrast(m) {return m.some(v=>v!==m[0])}
  const cache=new Map()
  const sums=new Map()
  const cases={}
  let explicit=0
  // At zero deltas the reference is identical to the stored twin.
  for(let s=-6;s<=6;s++) for(const d of [-1,0,1]) {
    const written=sign(s)
    const stored=sign(Math.max(-3,Math.min(3,written+d)))
    const relative=sign(sign(s)+d)
    check(stored===relative,'different initial edit kernel')
  }
  function model(weights) {
    // All earlier units retain their values when we change a later template.
    const key=weights.map(r=>r.map(sign).join('')).join('/')
    if(cache.has(key)) return cache.get(key)
    const state=[]
    function apply(row) {
      const result=new Int16Array(729)
      for(let i=0;i<729;i++) {
        const prev=Math.floor(i/3)
        let x=sign(row[0])*grid[i%3]
        for(let j=1;j<row.length;j++) x+=sign(row[j])*state[j-1][prev]
        result[i]=clamp(x)
      }
      return result
    }
    const result=[]
    for(const row of weights) {
      const base=row.map(sign)
      const now=apply(base), shifts=[]
      for(let j=0;j<row.length;j++) {
        shifts.push(directions.map(d=>{
          const changed=base.slice()
          changed[j]=d
          const v=apply(changed)
          let n=0,first=-1
          for(let i=0;i<729;i++) if(sign(v[i])!==sign(now[i])) {
            if(first<0) first=i
            n++
          }
          return {n,first,old:sign(now[first]),fresh:sign(v[first])}
        }))
        const deleted=base.slice()
        deleted[j]=0
        const v=apply(deleted)
        let n=0,first=-1
        for(let i=0;i<729;i++) if(sign(v[i])!==sign(now[i])) {
          if(first<0) first=i
          n++
        }
        shifts[j].push({n,first,old:sign(now[first]),fresh:sign(v[first])})
      }
      state.push(now)
      result.push(shifts)
    }
    cache.set(key,result)
    return result
  }
  function replay(rows,motors,which,input,d,history) {
    const after=rows.map(row=>row.map(sign)), changed=after[which]
    changed[input]=sign(rows[which][input]+d)
    const original=rows[which].map(sign)
    const alternatives=[original,changed,original]
    const transfer=motors[which].map(moved)
    const step=rowList=>{
      let values=rowList.map(()=>0)
      for(let i=5;i>=0;i--)
        values=rowList.map(row=>clamp(row.slice(1).reduce((x,w,j)=>x+w*values[j],row[0]*history[i])))
      return values.map(sign)
    }
    const v=step(after)
    const ref=motors[0].map((_,a)=>v.reduce((s,x,j)=>s+x*motors[j][a],0))
    return alternatives.map((tail,m)=>{
      const signs=step([...after,tail])
      const diff=ref.map((value,a)=>{
        const t=m===2?0:transfer[a]
        return signs.slice(0,-1).reduce((s,x,j)=>s+x*(motors[j][a]-(which===j?t:0)),0)
                    +t*signs.at(-1)-value
      })
      return contrast(diff)
    })
  }
  for(let part=1;part<=8;part++) {
    const csv=read('origin_link/independent/data/graphs_0'+part+'.csv')
    for(const line of csv.trimEnd().split('\n').slice(1)) {
      const [seed,phase,width,count,code]=line.split(','), n=+width
      const key=seed+'/'+phase
      if(!sums.has(key)) sums.set(key,{phase,seed,size:0,effective:0,changed:0,affected:0})
      const out=sums.get(key)
      if(!n || n>=6) continue
      out.size+=+count
      const rows=[],motors=[]
      let p=0
      const next=()=>'fedcba0123456'.indexOf(code[p++])-6
      for(let k=0;k<n;k++) {
        const sensor=next()
        motors.push(Array.from({length:7},next))
        rows.push([sensor,...Array.from({length:k},next)])
      }
      check(code.length===p,'width')
      const effects=model(rows)
      for(let k=0;k<n;k++) {
        const transfer=motors[k].map(moved)
        const weight=count/n/(2*(k+1))
        for(let j=0;j<=k;j++) for(const d of directions) {
          const s=rows[k][j]
          const y=Math.max(-6,Math.min(6,s+d))
          const original=sign(s), newSign=sign(y)
          const changes=newSign!==original
          const stat=effects[k][j][newSign===0?2:newSign===1?1:0]
          check(changes || !stat.n,'sign alias')
          if(changes) out.effective+=weight
          const hit=contrast(transfer)&&stat.n>0
          if(hit) {
            out.changed+=weight
            out.affected+=weight*stat.n/729
          }
          if((hit && !cases[phase]) || (+seed%29===0 && count>1 && k===n-1 && j===k)) {
            const index=stat.first<0?413:stat.first
            const history=Array.from({length:6},(_,l)=>grid[Math.floor(index/3**l)%3])
            const [fixed,relative,silent]=replay(rows,motors,k,j,d,history)
            check(fixed===hit && !relative && !silent,'explicit motor contrast')
            explicit++
            if(hit && !cases[phase]) cases[phase]={seed,code,rows,template:k,input:j,step:d,
              original:motors[k],transfer,history,templateSign:stat.fresh,storedSign:stat.old,
              affected:stat.n}
          }
        }
      }
    }
  }
  const header=['phase','seed','eligible','effective','stored','exposure','relative','silent']
  const rows=[header]
  const totals=[['grid','phase','origins','eligible','effective','stored','exposure',
                 'storedGivenEffective','relative','silent','positive']]
  for(const phase of ['source','end']) {
    const group=[...sums.values()].filter(v=>v.phase===phase)
    let agents=0, hits=0, changed=0, affected=0, effective=0
    check(group.length===(phase==='source'?209:10),'groups')
    for(const x of group) {
      check(x.size && x.affected<=x.changed+1e-8 && x.changed<=x.effective+1e-8,'accounting')
      const a=x.effective/x.size,b=x.changed/x.size,c=x.affected/x.size
      rows.push([phase,x.seed,x.size,...[a,b,c].map(v=>v.toFixed(12)),0,0])
      agents+=x.size
      effective+=a;changed+=b;affected+=c
      hits+=Number(b>0)
    }
    check(agents===(phase==='source'?82645:3507),'population')
    totals.push([grid.join('/'),phase,group.length,agents,
      ...[effective,changed,affected].map(v=>(v/group.length).toFixed(12)),
      (changed/effective).toFixed(12),0,0,hits])
  }
  const render=t=>t.map(r=>r.join(',')).join('\n')+'\n'
  return {panel:render(rows),rates:render(totals),explicit,cases}
}

function verifyGrid(read,sha,grid) {
  const local = p => read('duplication/access/'+p)
  for(const [p,digest] of Object.entries(JSON.parse(local('inputs.json'))))
    if (sha(read(p))!==digest) throw Error('different input '+p)
  const {panel,rates,...audit}=stress(read,grid)
  const base='background_'+grid.join('_')
  for(const [suffix,body] of [['.csv',panel],['_summary.csv',rates],
                             ['.json',JSON.stringify(audit,null,2)+'\n']])
    if (local(base+suffix)!==body) throw Error('different '+base+suffix)
  return [grid,audit.explicit]
}

for(const grid of [[1,16,31],[20,21,22],[100,500,900]]) console.log(verifyGrid(read,sha,grid))
