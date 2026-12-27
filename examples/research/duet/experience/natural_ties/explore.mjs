// Explore the sealed measurement field without accessing any test-field outcomes.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
const read = p => readFileSync(new URL('../'+p, import.meta.url),'utf8')
const sha = s => createHash('sha256').update(s).digest('hex')

function explore(read,sha) {
  function check(x,msg) { if (!x) throw Error(msg) }
  function csv(s) {
    const [head,...lines]=s.trimEnd().split('\n'), cols=head.split(',')
    return lines.map(line=>{
      const v=line.split(',')
      check(v.length===cols.length,'schema')
      return Object.fromEntries(cols.map((k,i)=>[k,v[i]]))
    })
  }
  const measurement = f=>read('natural_ties/measurement/'+f)
  for(const [name,hash] of Object.entries(JSON.parse(measurement('records.json'))))
    check(sha(measurement(name))===hash,'measurement digest '+name)
  const profiles=csv(measurement('profiles.csv')).map(r=>Object.fromEntries(
    Object.entries(r).map(([k,v])=>[k,k==='age'?v:Number(v)])))
  const earlier=csv(read('origin_link/no_new/census/census.csv')).filter(r=>r.phase==='hard')
  const later=csv(read('origin_link/independent/data/origins.csv')).filter(r=>Number(r.alive72000))
  const labels=new Map()
  function label(r,n,counts) {
    const types=['C-B','A-2B+C','C-A'].filter((_,i)=>2*counts[i]>n)
    check(types.length===1 && !labels.has(+r.seed),'ambiguous majority')
    labels.set(+r.seed,{type:types[0],n:+n,counts:counts.map(Number)})
  }
  for(const r of earlier) if (+r.seed!==3869184017) label(r,r.living,[r.older,r.curve,r.gap])
  for(const r of later) label(r,r.alive72000,[r.end_prior,r.end_curvature,r.end_two_step])
  check(earlier.length===10 && later.length===10 && labels.size===19,'surviving origins')
  const windows=csv(measurement('windows.csv')).filter(r=>r.mode==='-2')
  const forecasts=csv(measurement('forecast.csv'))
  check(windows.length===19 && profiles.length===38 && forecasts.length===57,'inputs')
  const joint=[['seed','dominant','active','prior','curve','gap','tieRate','otherRate','ratio',
                'tieScorePerInput','otherScorePerInput','matchedGap','flag']]
  function total(group,k) {return group.reduce((s,r)=>s+Number(r[k]),0)}
  function signs(d) {
    const wins=d.filter(x=>x>0).length, losses=d.filter(x=>x<0).length
    const n=wins+losses
    let choose=1,p=0
    for(let i=0;i<=n;i++) {
      if(Math.abs(2*i-n)>=Math.abs(wins-losses)) p+=choose/2**n
      choose=choose*(n-i)/(i+1)
    }
    return {wins,losses,ties:d.length-n,p,adjusted:Math.min(1,8*p)}
  }
  const out={sample:{}}
  for(const k of ['ticks','decisions','sampled','births','checked_copies'])
    out.sample[k]=total(windows,k)
  function summarize(group) {
    const sum=k=>total(group,k)
    const gap=sum('tie_only')-sum('other_only')
    const omit=group.map(r=>(gap-r.tie_only+r.other_only)/(sum('pairs')-r.pairs))
    const result={origins:group.length,pairs:sum('pairs'),tiedOnly:sum('tie_only'),
      otherOnly:sum('other_only'),both:sum('both'),neither:sum('neither'),
      matchedGap:gap/sum('pairs'),omitOne:[Math.min(...omit),Math.max(...omit)]}
    for(const g of ['tie','other']) {
      const n=k=>sum(g+'_'+k)
      result[g]={eligible:n('eligible'),input:n('input'),scores:n('scores'),actions:n('actions'),
        toRest:n('to_rest'),toFood:n('to_food'),matched:(sum(g+'_only')+sum('both'))/sum('pairs'),
        inputRate:n('input')/n('eligible'),scorePerInput:n('scores')/n('input'),
        choicePerScore:n('actions')/n('scores'),choicePerInput:n('actions')/n('input')}
    }
    return result
  }
  for(const age of ['C','D']) {
    const rows=profiles.filter(x=>x.age===age)
    check(rows.length===19 && new Set(rows.map(r=>r.seed)).size===19,'paired origins')
    for(const r of rows) {
      const w=windows.find(x=>+x.seed===r.seed)
      check(w && +w.field===r.field && +w.ticks===3600 && +w.start===72000 &&
            +w.native_mutations===0 && +w.checked_copies===2*w.births,'measurement')
      for(const [k,v] of Object.entries(w)) if(k.startsWith(age+'_'))
        check(+v===r[k.slice(2)],'profile reconstruction')
      check(r.pairs===r.neither+r.both+r.tie_only+r.other_only && r.pairs>0,'pairs')
      for(const g of ['tie','other']) {
        const get=k=>r[g+'_'+k]
        check(get('eligible')>=get('input') && get('input')>=get('scores') &&
              get('scores')>=get('actions') && get('actions')>=get('to_rest')+get('to_food'),
              'count order')
      }
      const rate=r.tie_actions/r.tie_eligible, other=r.other_actions/r.other_eligible
      const flag=Number(Math.min(r.tie_eligible,r.other_eligible)>=1000 && rate>=0.01 && rate>=2*other)
      const keys=forecasts.filter(x=>+x.seed===r.seed)
      check(r.flag===flag && keys.length===3 && keys.every(f=>+f.control===1 &&
        +f[age+'_all']===1-flag && +f[age+'_tie']===1-flag && +f[age+'_unequal']===1),'forecast')
      const a=labels.get(r.seed)
      if(age==='C') joint.push([r.seed,a.type,a.n,...a.counts,rate,other,rate/other,
        r.tie_scores/r.tie_input,r.other_scores/r.other_input,(r.tie_only-r.other_only)/r.pairs,flag])
    }
    out[age]=summarize(rows)
    out[age].tests={
      eligible:signs(rows.map(r=>r.tie_actions*r.other_eligible-r.other_actions*r.tie_eligible)),
      changedInput:signs(rows.map(r=>r.tie_actions*r.other_input-r.other_actions*r.tie_input)),
      matched:signs(rows.map(r=>r.tie_only-r.other_only)),
      count:signs(rows.map(r=>r.tie_actions-r.other_actions))}
    if (age==='C') {
      out.prior=summarize(rows.filter(r=>labels.get(r.seed).type==='C-B'))
      out.alternatives=summarize(rows.filter(r=>labels.get(r.seed).type!=='C-B'))
    }
  }
  const ordered=joint.slice(1).sort((a,b)=>a[8]-b[8])
  return {'decisions.json':JSON.stringify(out,null,2)+'\n',
          'wiring.csv':[joint[0],...ordered].map(r=>r.join(',')).join('\n')+'\n'}
}

function verify() {
  const result=explore(read,sha)
  for (const [k,v] of Object.entries(result))
    if (v!==read('natural_ties/'+k)) throw Error('different '+k)
  return JSON.parse(result['decisions.json']).sample
}
console.log(verify())
