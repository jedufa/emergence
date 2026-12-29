'use strict';
// The two controllers and the original selection experiments are in the main Git bundle.
// No external dependencies. Invoke node analysis.js from this directory.
const s = require('./inputs.json')
const assert = require('node:assert/strict')
function predict({code,strong,mode,days=192,error=1/8,sw=1/32,blank=0,rate=.2,firstOnly=false}){
 const c=Array.from(code,Number)
 if(c.length!==56)throw Error('invalid')
 if(mode!=='native')c[8+strong*6+2]=mode==='keep'?strong:0
 const blankStep=(mass,h)=>{
  const out=new Float64Array(16)
  for(let i=0;i<16;i++){
   const state=i>>1,s=i&1,addr=c[10+6*state]*2
   if(c[state]&2 && mass[i]>0)throw Error('unexpected blank gather')
   out[addr+s]+=mass[i]*(1-h)
   out[addr+(s^1)]+=mass[i]*h
  }
  return out
 }
 let mass=new Float64Array(16);mass[0]=mass[1]=.5
 let net=0,good=0,harm=0,rest=0,correct=0
 for(let day=0;day<days;day++){
  let out=new Float64Array(16)
  for(let i=0;i<16;i++){
   if(!mass[i])continue
   const z=i>>1,s=i&1
   for(let j=0;j<2;j++)for(let q=0;q<2;q++){
    const a=2*q,p=mass[i]*(j===s?1-sw:sw)*.5
    const willPay=j===q?1-error:error
    const eat=c[z]>>a&1,win=eat*willPay
    const addr=8+6*z+a*2
    out[c[addr]*2+j]+=p*(1-win)
    out[c[addr+1]*2+j]+=p*win
    good+=p*win
    harm+=p*(eat-win)
    rest+=p*(1-eat)
    correct+=p*(eat?win:1-willPay)
   }
  }
  if(day+1<days && rate){
   mass=out.map(x=>x*(1-rate))
   for(let k=1;k<=5;k++){
    out=blankStep(out,(firstOnly&&k>1)?0:blank)
    for(let i=0;i<16;i++)mass[i]+=out[i]*rate/5
   }
  }else mass=out
 }
 net=good*9-harm*10-rest-(days-1)*rate*3
 if(Math.abs(mass.reduce((a,b)=>a+b)-1)>1e-10||Math.abs(good+harm+rest-days)>1e-7)throw Error("mass")
 return {net,good,harm,rest,accuracy:correct/days}
}

function life({code,strong,mode,days=192,error=1/8,sw=1/32,blank=0,rate=.2,nonlethal=false}){
 const c=Array.from(code,Number)
 if(mode!=='native')c[8+strong*6+2]=mode==='keep'?strong:0
 if(sw<0||sw>.5)throw Error('switch range')
 // Build a conditional law for the hidden sign and controller immediately after each signed gather or refusal.
 const stride=64+9*days+1
 const jumps=Array.from({length:16},()=>new Map())
 for(let i=0;i<16;i++){
   let z=i>>1,s=i%2
   for(let j=0;j<2;j++)for(let q=0;q<2;q++)for(let flip=0;flip<2;flip++){
     const pr=(s===j?1-sw:sw)*.5*(flip?error:1-error)
     const take=c[z]>>(2*q)&1
     const ok=take&&((q^flip)===j)
     const change=take?(ok?9:-10):-1
     const state=c[8+6*z+4*q+(ok?1:0)]
     const k=(state*2+j)*32+change+10
     if(pr)jumps[i].set(k,(jumps[i].get(k)||0)+pr)
   }
 }
 let reach=new Set([0,1])
 for(let i of reach){
   for(let [k] of jumps[i]){
      const target=k>>5
      reach.add(target)
      if(!rate)continue
      let z=target>>1
      for(let j=0;j<5;j++){
        if(c[z]&2)throw Error('unexpected blank behavior')
        z=c[10+6*z]
        reach.add(z*2);reach.add(z*2+1)
      }
   }
 }
 // Without lethality, only total mass and income matter.
 let S=nonlethal?1:stride
 let current=new Float64Array(16*S),next=current.slice(),after=current.slice()
 current[nonlethal?0:64]=current[S+(nonlethal?0:64)]=.5
 let net=0,death=0,overshoot=0,reached=0,gather=0,harm=0
 for(let day=0;day<days;day++){
   after.fill(0)
   let limit=nonlethal?0:64+day*9
   for(let i of reach){
     for(let [k,p] of jumps[i]){
       let pos=i*S,end=(k>>5)*S,delta=(k&31)-10,tot=0
       if(nonlethal){tot=p*current[pos];after[end]+=tot}
       else {
         for(let e=1;e<=limit;e++){
           const v=current[pos+e]*p
           if(!v)continue
           tot+=v
           if(e+delta>0)after[end+e+delta]+=v
           else {death+=v;overshoot-=v*(e+delta)}
         }
       }
       reached+=tot;net+=delta*tot
       if(delta!==-1)gather+=tot
       if(delta===-10)harm+=tot
     }
   }
   if(day+1===days||!rate){let tmp=current;current=after;after=tmp;continue}
   next.fill(0)
   for(let i of reach){
     let z=i>>1,s=i&1,begin=i*S
     for(let length=0;length<=5;length++){
       if(length)z=c[10+6*z]
       let p=length?rate/5:1-rate
       let r=.5*(1-(1-2*blank)**length)
       let target=(z*2+s)*S,alt=(z*2+(1-s))*S
       let sum=0
       if(nonlethal){
         sum=after[begin]*p;next[target]+=(1-r)*sum;next[alt]+=r*sum
       }else{
         for(let e=1;e<=length;e++){
           let v=after[begin+e]*p
           death+=v;net-=v*e
         }
         const max=limit+9
         for(let e=length+1;e<=max;e++){
           const v=after[begin+e]*p
           if(!v)continue
           sum+=v
           next[target+e-length]+=(1-r)*v
           next[alt+e-length]+=r*v
         }
       }
       net-=length*sum
     }
   }
   let tmp=current;current=next;next=tmp
 }
 let alive=current.reduce((a,b)=>a+b),final=current.reduce((a,v,i)=>a+(i%S)*v,0)
 if(Math.abs(alive+death-1)>1e-8||(!nonlethal&&Math.abs(net-(final-overshoot-64))>1e-6))throw Error('accounting '+[net,alive,death,final,overshoot])
 return {net,alive,reached,gather,harm,liveEnergy:nonlethal?null:final,overshoot}
}

function randbelow(seed){
 const t=new Uint32Array(624);t[0]=19650218
 for(let j=1;j<t.length;j++)t[j]=Math.imul(1812433253,t[j-1]^(t[j-1]>>>30))+j
 let n=1
 for(let j=0;j<624;j++){
   t[n]=(t[n]^Math.imul(t[n-1]^(t[n-1]>>>30),1664525))+seed
   if(++n===624){t[0]=t[623];n=1}
 }
 for(let j=0;j<623;j++){
   t[n]=(t[n]^Math.imul(t[n-1]^(t[n-1]>>>30),1566083941))-n
   if(++n===624){t[0]=t[623];n=1}
 }
 t[0]=2147483648;n=624
 const take=()=>{
   if(n===624){
     for(let j=0;j<624;j++){
       let v=(t[j]&2147483648)|(t[(j+1)%624]&2147483647)
       t[j]=t[(j+397)%624]^(v>>>1)^(v&1?0x9908b0df:0)
     }n=0
   }
   let y=t[n++]; y^=y>>>11;y^=(y<<7)&0x9d2c5680;y^=(y<<15)&0xefc60000;y^=y>>>18
   return y>>>0
 }
 return k=>{let v;do{v=take()>>>Math.clz32(k)}while(v>=k);return v}
}

function play2(s,r,{count=4096,hazard=16,mistake=1,blank=0}={}){
 let codes=s.codes.flatMap((src,i)=>[s.strong[i],0].map(t=>{let c=Array.from(src,Number);c[10+s.strong[i]*6]=t;return c}))
 let stats=[0,1].map(()=>({n:count,w:0,l:0,t:0,total:0,square:0,a:0,b:0,u:0,v:0}))
 let e=[0,0,0,0],z=e.slice()
 const act=(cue,paid)=>{
  for(let i=0;i<4;i++){
   if(e[i]<=0)continue
   let c=codes[i],eat=(c[z[i]]>>cue)&1
   let good=!!(eat && paid)
   e[i]+=eat?(good?9:-10):-1
   z[i]=c[8+z[i]*6+cue*2+(good?1:0)]
  }
 }
 for(let n=0;n<count;n++){
  let sign=2*r(2);e.fill(64);z.fill(0)
  for(let j=0;j<192;j++){
    if(r(512)<hazard)sign=2-sign
    const paid=r(8)<mistake?2-sign:sign,cue=2*r(2)
    act(cue,paid===cue)
    if(j<191 && r(5)===0)for(let k=1+r(5);k>0;k--){
      if(blank && r(512)<blank)sign=2-sign
      act(1,false)
    }
  }
  for(let j=0;j<2;j++){
   let x=e[2*j],y=e[2*j+1],d=x-y,a=stats[j]
   a[d>0?'w':d<0?'l':'t']++;a.a+=x>0;a.b+=y>0;a.u+=(x>0 && y<=0);a.v+=(y>0 && x<=0);a.total+=d;a.square+=d*d
  }
 }
 return stats.map(x=>({...x,delta:x.total/count,se:Math.sqrt((x.square-x.total*x.total/count)/count/(count-1)),survival_pp:100*(x.a-x.b)/count}))
}

function adjusted(h){
 const correlation=.8+.04*[1,2,3,4,5].reduce((z,i)=>z+(1-2*h)**i,0)
 return (1-(1-2/32)/correlation)/2
}

const reference=require('./checks.json')
function contrast(i,blank,opt={}){
 const run=mode=>life({code:s.codes[i],strong:s.strong[i],mode,blank,...opt})
 const keep=run('keep'),reset=run('reset')
 return {i,blank,opts:opt,keep,reset,energy:keep.net-reset.net,survival_pp:100*(keep.alive-reset.alive)}
}
function close(a,b,tol=1e-8){
 if(typeof b==='number')assert.ok(Number.isFinite(a)&&Math.abs(a-b)<tol,JSON.stringify([a,b]))
 else if(typeof b==='object'&&b)for(let k of Object.keys(b))close(a[k],b[k],tol)
 else assert.equal(a,b)
}
function bracket(i,metric,adjust){
 let lo=0, hi=adjust ? .06 : 1/32
 const value=x=>contrast(i,x,adjust?{sw:adjusted(x)}:{})[metric]
 assert.ok(value(lo)>0&&value(hi)<0)
 for(let j=0;j<12;j++){
  const m=(lo+hi)/2
  if(value(m)>0)lo=m
  else hi=m
 }
 return {lo,hi}
}
const result={}
result.core=reference.core.map(v=>contrast(v.i,v.blank,v.opts))
close(result.core,reference.core)
result.matched=reference.matched.map(v=>contrast(v.i,v.blank,{sw:adjusted(v.blank)}))
close(result.matched,reference.matched)
result.samples={}
for(const [key,seed,count,blank] of [['old',49170512,4096,0],['stable',49190512,65536,0],['moving',49190512,65536,16]]){
 result.samples[key]=play2(s,randbelow(seed),{count,blank})
 close(result.samples[key],reference.samples[key])
}
result.long_run=[]
for(let i=0;i<2;i++){
 let row=[]
 for(let k=0;k<=128;k++){
  const blank=k/256
  const get=(mode,error)=>predict({code:s.codes[i],strong:s.strong[i],mode,blank,error})
  const d=get('keep',1/8).net-get('reset',1/8).net
  const reliable=get('keep',0).net-get('reset',0).net
  if(k)assert.ok(d<row[k-1][1])
  assert.ok(reliable<0)
  row.push([blank,d,reliable])
  if([0,8,32,64,128].includes(k)){
   const a=contrast(i,blank,{nonlethal:true})
   close(a.energy,d)
  }
 }
 result.long_run.push(row)
}
result.bounds=[]
for(let i=0;i<2;i++){
 const a={pool:s.pool[i],energy:bracket(i,'energy',false),survival_pp:bracket(i,'survival_pp',false),
   energy_matched:bracket(i,'energy',true),survival_pp_matched:bracket(i,'survival_pp',true)}
 result.bounds.push(a)
 console.error(JSON.stringify(a))
}
console.log(JSON.stringify(result,null,2))
