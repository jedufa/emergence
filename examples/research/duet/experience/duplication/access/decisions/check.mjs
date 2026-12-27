// Necessary winner changes without guessing any unrecorded native score.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
const read = p => readFileSync(new URL('../../../'+p, import.meta.url), 'utf8')
const sha = s => createHash('sha256').update(s).digest('hex')

function decisions(read) {
  function check(v,msg) {if(!v) throw Error(msg)}
  const parse=s=>s.split(' ').map(Number)
  const {sign,abs,trunc}=Math
  function input(k) {
    const [head,...lines]=read('filters/inheritance/coordinates/'+k+'.csv').trimEnd().split('\n')
    const keys=head.split(',')
    return lines.map(l=>{
      const v=l.split(',')
      check(v.length===keys.length,'schema')
      return Object.fromEntries(keys.map((h,i)=>[h,v[i]]))
    })
  }
  const specs=input('audit').filter(x=>+x.first_step)
  const rows=input('choices')
  check(rows.length===54 && specs.length===27,'archive coverage')
  const same=(x,y)=>x.every((v,i)=>y[i]===v)
  const contrasts=(x,y)=>x.every((v,i)=>v-y[i]===x[0]-y[0])
  const gain=96
  const head='field comparison encoding step slot uid action age history'.split(' ')
  function decode(row) {
    const strands=[row.strand0,row.strand1].map(s=>{
      const [n,...values]=parse(s)
      check(n>=0 && n<=6 && values.length===n*(n+9) && values.every(x=>abs(x)<=3),'strand')
      return {n,values}
    })
    const get=i=>strands.reduce((a,s)=>a+(s.values[i]||0),0)
    const n=Math.max(...strands.map(x=>x.n))
    const units=[],motors=[]
    for(let i=0;i<n;i++) {
      const o=i*(i+9)
      units.push([sign(get(o)),...Array.from({length:i},(_,j)=>sign(get(o+9+2*j)))])
      motors.push(Array.from({length:7},(_,j)=>get(o+2+j)))
    }
    const hist=parse(row.history)
    check(hist.length===Math.min(6,+row.age),'age')
    function state(graph) {
      let v=graph.map(()=>0)
      for(let k=hist.length-1;k>=0;k--) v=graph.map(w=>{
        let x=hist[k]*sign(w[0])
        for(let j=1;j<w.length;j++) x+=v[j-1]*sign(w[j])
        return Math.max(-1023,Math.min(1023,x))
      })
      return v.map(sign)
    }
    const stored=parse(row.scores)
    const v=state(units)
    check(stored.length===7 && stored.every((x,k)=>
      x===motors.reduce((s,m,i)=>s+m[k]*v[i]*gain,0)),'memory scores')
    return {n,units,motors,stored,v,state}
  }

  function certify(a,b,base,other,test) {
    const strict=test[b]-test[a]>other[b]-other[a]
    const exact=contrasts(test,other)
    const retained=contrasts(test,base) ||
      test.every((x,k)=>k===a || test[a]-x>base[a]-base[k])
    const forced=strict||exact
    check(!(forced&&retained),'incompatible')
    return {vector:+!same(test,base),different:+!contrasts(test,base),
            forced:+forced,exact:+exact,strict:+strict,retained:+retained,open:+(!forced&&!retained)}
  }
  const effects='vector different forced exact strict retained open'.split(' ')
  const arms=['blank','silent','random','relative']
  const all=[head.concat(['width','rule','proposals','denominator'],effects)]
  const examples={}
  const pool=arms.map(()=>[])
  for(const s of specs) {
    const pair=rows.filter(r=>s.field===r.field && s.arm===r.comparison)
    check(pair.length===2 && pair[0].encoding===s.arm.split('_')[0]+'_IR' &&
      pair[1].encoding===s.arm && pair[0].history===pair[1].history && pair[0].age===pair[1].age,
      'pair')
    const decoded=pair.map(decode)
    for (let side=0;side<2;side++) {
      const r=pair[side], a=+r.action,b=+pair[1-side].action
      check(a!==b && a===+(side?s.new_action:s.ir_action) && r.uid===s.uid &&
            r.slot===s.slot && r.step===s.first_step,'audit identity')
      const {n,units,motors,stored,v,state}=decoded[side]
      const other=decoded[1-side].stored
      const info=head.map(k=>r[k])
      if(n===6 || !n) {
        all.push([...info,n,'ineligible',0,0,...effects.map(()=>'')])
        continue
      }
      arms.forEach((arm,index)=>{
        const tally=Object.fromEntries(effects.map(k=>[k,0]))
        let proposals=0,den=0
        for(let t=0;t<n;t++) {
          const values=units[t].concat(Array(n-t).fill(0))
          const support=values.map((v,k)=>v?k:-1).filter(k=>k>=0)
          const patterns=arm==='random'?2**support.length:1
          // 32 is a common denominator for all supports up to five.
          const weight=32/patterns
          for(let mask=0;mask<patterns;mask++) {
            const w=values.slice()
            if(arm==='random') support.forEach((p,k)=>{w[p]=(mask>>k)&1?1:-1})
            if(arm==='blank') w.fill(0)
            const m=arm==='relative'?motors[t].map(x=>trunc(x/2)):Array(7).fill(0)
            function score(inputs,out) {
              const y=state([...units,inputs]).at(-1)
              const sub=arm==='relative'?v[t]:0
              return stored.map((x,k)=>x+gain*out[k]*(y-sub))
            }
            check(same(score(w,m),stored),'pre-edit neutrality')
            for(let pos=0;pos<n+8;pos++) for(const step of [-1,1]) {
              const x=w.slice(),y=m.slice()
              if(pos<=n) x[pos]+=step
              else {
                const j=pos-n-1
                y[j]=Math.max(-3,Math.min(3,y[j]+step))
              }
              const edited=score(x,y)
              const c=certify(a,b,stored,other,edited)
              for(const k of effects) tally[k]+=c[k]*weight
              den+=weight
              proposals++
              if(c.forced && !examples[arm]) examples[arm]={
                ...Object.fromEntries(head.map(k=>[k,r[k]])),a,b,stored,other,edited,
                template:t,inputs:w,outputs:m,pos,delta:step,changedInputs:x,changedOutputs:y,certificate:c}
            }
          }
        }
        check(den===32*n*2*(n+8) && tally.forced+tally.retained+tally.open===den,'denominator')
        all.push([...info,n,arm,proposals,den,...effects.map(k=>tally[k])])
        pool[index].push({r,proposals,den,tally})
      })
    }
  }
  const totals=[['rule','sides','fields','unweightedProposals','sidesWithForced','fieldsWithForced',
                  ...effects]]
  arms.forEach((arm,i)=>{
    const g=pool[i], hit=g.filter(row=>row.tally.forced)
    totals.push([arm,g.length,new Set(g.map(v=>v.r.field)).size,g.reduce((s,v)=>s+v.proposals,0),
      hit.length,new Set(hit.map(v=>v.r.field)).size,...effects.map(k=>
        (g.reduce((s,v)=>s+v.tally[k]/v.den,0)/g.length).toFixed(12))])
  })
  const render=t=>t.map(r=>r.join(',')).join('\n')+'\n'
  return {'decisions.csv':render(all),'bounds.csv':render(totals),
          'examples.json':JSON.stringify(examples,null,2)+'\n'}
}

function verifyDecisions(read,sha) {
  const local=p=>read('duplication/access/decisions/'+p)
  for(const [p,h] of Object.entries(JSON.parse(local('inputs.json'))))
    if(sha(read(p))!==h) throw Error('different input '+p)
  const outputs=decisions(read)
  for(const [p,v] of Object.entries(outputs))
    if(v!==local(p)) throw Error('different output '+p)
  return outputs['bounds.csv']
}
console.log(verifyDecisions(read,sha))
