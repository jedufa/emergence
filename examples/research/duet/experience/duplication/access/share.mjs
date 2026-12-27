// Terminal growth on archived active graphs. No reconstruction of parental DNA.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
const read = p => readFileSync(new URL('../../'+p, import.meta.url),'utf8')
const sha = s => createHash('sha256').update(s).digest('hex')

function shareStudy(read,grid) {
  function check(v,msg) { if(!v) throw Error(msg) }
  const {sign,abs,trunc} = Math
  const clip=x=>Math.min(1023,Math.max(-1023,x))
  const contrast=v=>v.some(x=>x!==v[0])
  const path='origin_link/independent/data/'
  const labels=['oldContrast','newContrast','lostContrast','blank','silent','random','share',
                'kept','blankOlder','silentOlder','randomOlder','shareOlder','keptOlder']
  let assignments=0, explicit=0, saturated=0
  for(let x=-3;x<=3;x++) for(let y=-3;y<=3;y++) {
    const s=x+y, t=trunc(s/2)
    check(abs(t)<=3 && abs(x-t)<=3 && x-t+y+t===s,'redistribution')
    for(let v=-1023;v<=1023;v++) {
      check(s*sign(v)===(x-t+y)*sign(v)+t*sign(v),'motor sum')
      assignments++
    }
  }
  const cache=new Map()
  const histories=Array.from({length:729},(_,i)=>
    Array.from({length:6},(_,j)=>grid[Math.floor(i/3**j)%3]))
  function compute(rows) {
    const key=rows.map(x=>x.join('')).join('/')
    if(cache.has(key)) return cache.get(key)
    const n=rows.length
    const values=[]
    function apply(row) {
      // Removing the newest trit supplies the preceding s(t-1) index.
      // Every dependency there is at most five steps deep.
      const out=new Int16Array(729)
      for(let i=0;i<729;i++) {
        let v=grid[i%3]*sign(row[0])
        const back=Math.floor(i/3)
        for(let j=1;j<row.length;j++) v+=sign(row[j])*values[j-1][back]
        saturated+=Number(abs(v)>1023)
        out[i]=clip(v)
      }
      return out
    }
    for(const row of rows) values.push(apply(row))
    const all=new Int32Array(729), past=new Int32Array(729)
    const first=[], fixed=[]
    for(let i=0;i<729;i++) {
      let g=0
      for(const v of values) g=3*g+1+sign(v[i])
      const h=g*9+i%9
      if(first[g]===undefined) first[g]=i
      if(fixed[h]===undefined) fixed[h]=i
      all[i]=first[g]; past[i]=fixed[h]
    }
    const memo=new Map()
    function split(w) {
      const code=w.map(sign).join(',')
      if(memo.has(code)) return memo.get(code)
      const v=apply(w)
      let any=0,older=0
      for(let i=0;i<729;i++) {
        if(sign(v[i])!==sign(v[all[i]])) any=1
        if(sign(v[i])!==sign(v[past[i]])) older=1
      }
      check(older<=any,'nested')
      if(cache.size%100===0) {
        const graph=[...rows,w]
        for(let i=0;i<729;i+=37) {
          let state=graph.map(()=>0)
          for(let t=5;t>=0;t--) {
            state=graph.map(row=>{
              let x=histories[i][t]*sign(row[0])
              for(let j=1;j<row.length;j++) x+=sign(row[j])*state[j-1]
              return clip(x)
            })
          }
          check(state[n]===v[i] && values.every((u,j)=>u[i]===state[j]),'direct six steps')
          explicit++
        }
      }
      const result=[any,older]
      memo.set(code,result)
      return result
    }
    const empty=Array(n+1).fill(0)
    check(split(empty)[0]===0,'blank')
    const result=rows.map((row,t)=>{
      const w=empty.slice(),indices=[]
      row.forEach((v,j)=>{if(v) {w[j]=v;indices.push(j)}})
      const twin=apply(w)
      check(twin.every((x,j)=>x===values[t][j]) && !split(w)[0],'truncated twin')
      const any=[0,0],random=[0,0]
      let example=null
      // An incoming edit of a row with seven zero motors cannot change scores.
      // A motor edit on an exact twin cannot separate an old-sign class.
      for(let j=0;j<=n;j++) for(const d of [-1,1]) {
        const test=w.slice()
        test[j]+=d
        const score=split(test)
        for(let i=0;i<2;i++) any[i]+=score[i]/(2*n+16)
        if(score[1] && !example) {
          const edited=apply(test)
          const b=edited.findIndex((x,k)=>sign(x)!==sign(edited[past[k]]))
          example={position:j,delta:d,histories:[histories[past[b]],histories[b]],
            oldSigns:values.map(u=>sign(u[b])),newSigns:[sign(edited[past[b]]),sign(edited[b])]}
        }
      }
      // Every motor step on a randomized row with zero motors creates contrast.
      for(let mask=0;mask<2**indices.length;mask++) {
        const shuffled=empty.slice()
        indices.forEach((p,k)=>{shuffled[p]=mask>>k&1 ? 1:-1})
        const hit=split(shuffled)
        for(let k=0;k<2;k++) random[k]+=14*hit[k]/((2*n+16)*2**indices.length)
      }
      return {any,random,example}
    })
    cache.set(key,result)
    return result
  }
  const populations=new Map(), sample={}
  const zero=()=>labels.map(()=>0)
  for(let i=1;i<=8;i++) {
    const lines=read(path+'graphs_0'+i+'.csv').trimEnd().split('\n')
    for(const line of lines.slice(1)) {
      const [seed,phase,width,count,code]=line.split(','), n=+width
      const k=phase+'/'+seed
      if(!populations.has(k)) populations.set(k,{phase,seed,count:0,eligible:0,sums:zero()})
      const p=populations.get(k)
      p.count+=+count
      if(!n || n===6) continue
      p.eligible+=+count
      let pos=0
      const get=()=>'fedcba0123456'.indexOf(code[pos++])-6
      const rows=[],motors=[]
      for(let j=0;j<n;j++) {
        const row=[sign(get())]
        motors.push(Array.from({length:7},get))
        for(let a=0;a<j;a++) row.push(sign(get()))
        rows.push(row)
      }
      check(pos===code.length && motors.flat().every(m=>abs(m)<=6),'expression')
      const effects=compute(rows)
      for(let j=0;j<n;j++) {
        const original=motors[j], moved=original.map(s=>trunc(s/2))
        const residual=original.map((s,k)=>s-moved[k])
        const on=Number(contrast(moved)), was=Number(contrast(original)), kept=Number(contrast(residual))
        check(on<=was && kept<=was && (kept || on || !was),'contrast')
        const {any,random,example}=effects[j]
        const data=[was,on,was-kept,0,0,random[0],on*any[0],kept*on*any[0],
                    0,0,random[1],on*any[1],kept*on*any[1]]
        for(let b=0;b<data.length;b++) p.sums[b]+=data[b]*count/n
        if(on && example && kept && !sample[phase]) {
          sample[phase]={seed,code,rows,template:j,original,moved,residual,...example}
        }
      }
    }
  }
  const output=[['phase','seed','living','eligible',...labels]]
  const summaries=[['grid','phase','origins','living','eligible','excludedOrigins',
    ...labels,...['any','older'].flatMap(x=>[x+'Positive',x+'Wins',x+'Losses',x+'Ties'])]]
  for (const phase of ['source','end']) {
    const group=[...populations.values()].filter(p=>p.phase===phase)
    check(group.length===(phase==='source'?209:10),'population count')
    const means=zero()
    const counts=[0,0,0,0,0,0,0,0]
    let excluded=0,living=0,eligible=0
    for(const p of group) {
      const m=p.sums.map(x=>p.eligible?Number((x/p.eligible).toFixed(12)):'')
      output.push([p.phase,p.seed,p.count,p.eligible,...m])
      living+=p.count;eligible+=p.eligible
      if(!p.eligible) { excluded++;continue }
      for(let b=0;b<m.length;b++) means[b]+=m[b]
      for(let i=0;i<2;i++) {
        const share=m[6+5*i],random=m[5+5*i]
        counts[4*i]+=Number(share>0)
        counts[4*i+(share-random>1e-10?1:random-share>1e-10?2:3)]++
      }
    }
    summaries.push([grid.join('/'),phase,group.length,living,eligible,excluded,
      ...means.map(x=>(x/(group.length-excluded)).toFixed(12)),...counts])
  }
  const render=t=>t.map(row=>row.join(',')).join('\n')+'\n'
  return {panel:render(output),rates:render(summaries),sample,explicit,saturated,assignments}
}

function verifyGrid(read,sha,grid) {
  const local = p => read('duplication/access/'+p)
  for(const [p,digest] of Object.entries(JSON.parse(local('inputs.json'))))
    if (sha(read(p))!==digest) throw Error('different input '+p)
  const {panel,rates,...audit}=shareStudy(read,grid)
  const base='share_'+grid.join('_')
  for(const [suffix,body] of [['.csv',panel],['_summary.csv',rates],
                             ['.json',JSON.stringify(audit,null,2)+'\n']])
    if (local(base+suffix)!==body) throw Error('different '+base+suffix)
  return [grid,audit.assignments,audit.explicit,audit.saturated]
}

for(const grid of [[1,16,31],[20,21,22],[100,500,900]]) console.log(verifyGrid(read,sha,grid))
