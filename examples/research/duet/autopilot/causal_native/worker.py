"""One recorded event. Ordinary actions and fees everywhere outside the declared intervention."""
import base64
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import zlib

from prospect import build,sim
from baseline.engine import decode,require

HERE = Path(__file__).resolve().parent
KERNEL = Path('engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu')
OPS = ('sham','reserve','cancel','extra','escrow','refund','pay_a','pay_b','refund_a','refund_b',
       'no_mating','no_mating_a','no_mating_b','rest')
RELAY = OPS[-4:]
FRAME = 'tick living energy births deaths rich'.split()
TARGET = 'tick uid a b site energy_a energy_b'.split()
RECEIPT = 'hit committed next_id after_a after_b paid_a paid_b external sensor_a sensor_b forced changed'.split()
LOCAL = 'tick uid action energy site alive intake sensor fee mate offspring'.split()
FAMILY = ('a','b','child')
HORIZON = 96
ROW = struct.Struct('<BhHII')


def source_id():
    return build.sha(b'\0'.join([build.source_id().encode()] + [
        (HERE/f).read_bytes() for f in ('worker.py','gate.hpp','observer.hpp')]))


def _replace(src,old,new):
    require(src.count(old)==1, 'missing or ambiguous native hook '+old)
    return src.replace(old,new)


def _kernel(src):
    at = '        const std::uint64_t child_id = header[kNextAgentId];'
    src = _replace(src,at,at+'''
        auto& gate_request=::causal_gate::request;
        const bool selected=gate_request.select(tick,child_id,ids[leader],ids[parent_b],site,
                                                energy[leader],energy[parent_b]);
        if (selected && gate_request.drop()) {
            if (gate_request.op!=::causal_gate::cancel) ++header[kNextAgentId];
            gate_request.next_id=int(header[kNextAgentId]);
            energy[leader]-=gate_request.charge(true);
            energy[parent_b]-=gate_request.charge(false);
            continue;
        }''')
    at = '        header[kNextAgentId] = child_id + 1u;'
    src = _replace(src,at,at+'''
        if (selected) {
            if (gate_request.op==::causal_gate::extra) ++header[kNextAgentId];
            gate_request.next_id=int(header[kNextAgentId]);
            // The ordinary split_fee will add 15 more to both before sensing.
            energy[leader]+=15-gate_request.charge(true);
            energy[parent_b]+=15-gate_request.charge(false);
        }''')
    at = '                const int act = action_get(j);'
    src = _replace(src,at,at+'''
                if (::causal_gate::request.barred(ids[j],tick)) return 1;''')
    at = '                if (actions_taken) actions_taken[slot] = action;'
    src = _replace(src,at,'''                if (::causal_gate::request.force(ids[slot],tick)) {
                    auto& r=::causal_gate::request;
                    r.proposed=action; ++r.forced; r.changed+=action!=0;
                    action=0;
                }
'''+at)
    at = '        gate::death(ids[slot], next_energy<=0, next_health<=0,'
    return _replace(src,at,'''        ::causal_gate::request.died(slot,tick,ids[slot],site,next_energy,
            next_health<=0,static_cast<int>(age[slot])>lifespan);
'''+at)


def _driver():
    s = '#include "gate.hpp"\n'+(build.ROOT/'prospect/native.cpp').read_text()
    mark = 'int main(int argc,char** argv){'
    s = _replace(s,mark,'#include "observer.hpp"\n'+mark)
    s = _replace(s,'while(std::cin>>f>>request){','''int operation,at,relay;
    unsigned suffix;
    causal_gate::Birth event{};
    while(std::cin>>f>>request>>operation>>suffix>>at>>relay>>event.tick>>event.uid
                  >>event.a>>event.b>>event.site>>event.energy_a>>event.energy_b){
        if(request!=0 || operation<0 || operation>causal_gate::rest) return 7;
        causal_gate::request={operation,at,event,relay};''')
    s = _replace(s,'const Habitat field(f,interleaved,2,limit,60);',
                   'const FutureField field(f,suffix,event.tick);')
    s = _replace(s,'Vote w(source,mode);','CausalWatch w(source,mode); w.frame(*copy,0);')
    return _replace(s,'        std::cout.flush();','        w.emit();')


def compile_exe(exe):
    exe = Path(exe).resolve()
    exe.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=exe.parent) as temp:
        tmp = Path(temp)
        native = tmp/'native'
        shutil.copytree(build.BASE/'native',native)
        vote = native/build.VOTE.relative_to(build.BASE/'native')
        body,_ = vote.read_text().split('int main(int argc,char** argv)')
        (tmp/'vote_body.hpp').write_text(body)
        folder = vote.parent.parent
        def edit(path,old,new):
            path.write_text(_replace(path.read_text(),old,new))
        edit(folder/'opening/long.cpp','const Habitat& env,','const auto& env,')
        edit(folder/'opening/world.cpp','energy[p]==gate::ready[p]-15',
             'energy[p]==gate::ready[p]-::causal_gate::request.actual_charge(uid,step)')
        # Audit energy intake for the action actually scheduled. Keep the
        # unconstrained controller prediction for its separate assertion.
        edit(folder/'growth/field.hpp','                    observer.value(z,j,shadow,key,expected[j],poison[site[j]]);',
             '                    observer.value(z,j,shadow,key,::causal_gate::request.force(id[j],tick) ? 0 : expected[j],poison[site[j]]);')
        edit(folder/'growth/field.hpp','assert(expected[j]==actions[j]);',
             '''if (::causal_gate::request.force(id[j],tick)) {
                        assert(expected[j]==::causal_gate::request.proposed && actions[j]==0);
                    } else assert(expected[j]==actions[j]);''')
        edit(folder/'growth/field.hpp',
             'const int x=env.kind==signal ? env.cue(site[j],tick+32) : int(e[j]);',
             'const int x=env.kind==signal ? env.cue(site[j],tick+32) : ::causal_gate::request.reading(id[j],tick,e[j]);')
        (native/KERNEL).write_text(_kernel((native/KERNEL).read_text()))
        (tmp/'worker.cpp').write_text(_driver())
        subprocess.run(['g++',*build.FLAGS,'-I',str(tmp),'-I',str(vote.parent),'-I',str(HERE),
                        str(tmp/'worker.cpp'),'-o',str(tmp/'worker')], check=True)
        (tmp/'worker').replace(exe)
    return source_id()


def _relay(op):
    head = op.partition('_at_')[0]
    for suffix, code in (('_sense_a',-1),('_sense_b',-2),('_bar_a',1),('_bar_b',2)):
        if head.endswith(suffix):
            return head[:-len(suffix)],code
    return head,0


def _request(seed,op,event,suffix):
    require(type(seed) is int and 0<seed<2**32 and type(op) is str,'invalid seed or operation')
    require(suffix is None or type(suffix) is int and 0<suffix<2**32,'invalid suffix')
    require(isinstance(event,dict) and set(TARGET)<=event.keys() and
            all(type(event[k]) is int and 0<=event[k]<2**31 for k in TARGET),'bad birth request')
    require(1<=event['tick']<=14400 and 0<event['a']<event['b']<event['uid'] and
            event['site']<1024 and all(60<=event[k]<=32767 for k in ('energy_a','energy_b')),
            'invalid birth')
    head,sep,when=op.partition('_at_')
    base, relay=_relay(op)
    if relay:
        require(base in ('sham','escrow','reserve','refund','pay_a','pay_b','refund_a','refund_b')
                and (relay>0)==bool(sep),'unsupported secondary probe')
    require(base in OPS,'unsupported operation')
    if not sep:
        return base,0
    require((base in RELAY or relay>0) and when.isascii() and when.isdigit() and str(int(when))==when
            and event['tick']<int(when)<=14400,'invalid one-tick action')
    return base,int(when)


def _values(line,label):
    kind,*vals=line.split(',')
    require(kind==label,'unexpected observation')
    return list(map(int,vals))


def _fates(stream,committed):
    family={}
    for role in FAMILY:
        uid,death,flags,t,mate,child,count=_values(stream.line(),'G')
        present=role!='child' or bool(committed)
        causes=[name for i,name in enumerate(('energy','health','age')) if flags & (1<<i)]
        family[role]=dict(uid=uid,present=present,death_tick=death or None,death_causes=causes,
                          first_mating=dict(tick=t,mate=mate,child=child) if t else None,
                          offspring_count=count,survived=present and not death)
    return family


def _pack(raw,ids):
    # Byte lanes compress better than the interleaved C++ output.
    lanes=b''.join(raw[i::ROW.size] for i in range(ROW.size))
    return dict(uids=ids,data=base64.b64encode(zlib.compress(lanes,3)).decode('ascii'),
                sha256=build.sha(raw))


def _unpack(item):
    block=item['bystanders']
    n=len(block['uids'])*(len(item['frames'])-item['target']['tick'])
    size=ROW.size*n
    codec=zlib.decompressobj()
    lanes=codec.decompress(base64.b64decode(block['data'],validate=True),size+1)
    require(len(lanes)==size and codec.eof and not codec.unused_data,'damaged bystander stream')
    raw=bytearray(size)
    for i in range(ROW.size):
        raw[i::ROW.size]=lanes[i*n:(i+1)*n]
    require(build.sha(raw)==block['sha256'],'bystander digest mismatch')
    return raw


def _state(code,e,site,mate,child):
    return dict(action=(code&7)-1,alive=int(code>=8),energy=e,site=site,mate=mate,offspring=child)


def bystander_rows(item):
    """Emit UID-aligned bystander observations, including each terminal action."""
    ids=item['bystanders']['uids']
    start=item['target']['tick']
    for i,row in enumerate(ROW.iter_unpack(_unpack(item))):
        if row[0]:
            yield dict(tick=start+i//len(ids),uid=ids[i%len(ids)],**_state(*row))


class Worker(sim.Session):
    def measure(self,seed,op,event,suffix=None):
        base,at=_request(seed,op,event,suffix)
        require(seed==self.seed and self.start['census']['living'],'wrong seed or extinct entry')
        self.send(' '.join(map(str,[seed,0,OPS.index(base),suffix or 0,at,_relay(op)[1],*[event[k] for k in TARGET]])))
        rows=[decode(self.line(),self.start) for _ in range(4)]
        nf,nl,*values=_values(self.line(),'CAUSAL')
        require(0<nf<=14401 and 0<=nl<=3*(HORIZON+1),'native trace size')
        receipt=dict(zip(RECEIPT,values,strict=True))
        frames=[dict(zip(FRAME,_values(self.line(),'F'),strict=True)) for _ in range(nf)]
        family=_fates(self,receipt['committed'])
        local=[dict(zip(LOCAL,_values(self.line(),'L'),strict=True)) for _ in range(nl)]
        ids=_values(self.line(),'UID')
        label,data=self.line().split(',',1)
        require(label=='HEX' and self.line()=='DONE','incomplete response')
        item=dict(op=op,target=dict(event),suffix=suffix,branch=dict(seed=seed,field=seed,mode=0,rows=rows),
                  frames=frames,receipt=receipt,family=family,local=local,
                  bystanders=_pack(bytes.fromhex(data),ids))
        verify(item,self.start,seed,op,event,suffix)
        return item


def _receipt(item,event,base):
    r=item['receipt']
    kept=base not in ('reserve','cancel','escrow','pay_a','pay_b')
    a=0 if base in ('reserve','cancel','pay_b','refund','refund_a') else 15
    b=0 if base in ('reserve','cancel','pay_a','refund','refund_b') else 15
    shift={'extra':2,'cancel':0}.get(base,1)
    expected=dict(hit=1,committed=int(kept),next_id=event['uid']+shift,
                  after_a=event['energy_a']-a,after_b=event['energy_b']-b,
                  sensor_a=event['energy_a']-a,sensor_b=event['energy_b']-b,
                  paid_a=a,paid_b=b,external=30*kept-a-b)
    _,relay = _relay(item['op'])
    if relay < 0:
        k='a' if relay==-1 else 'b'
        expected['sensor_'+k] = event['energy_'+k] - (15-expected['paid_'+k])
    require(set(r)==set(RECEIPT) and all(type(v) is int for v in r.values()) and
            all(r[k]==v for k,v in expected.items()),'unconfirmed birth, ID, fee or sensor')
    require(0<=r['changed']<=r['forced'] and (not r['forced'] or base=='rest'),'unrequested override')
    return kept


def _check_family(item,event,base,at,elapsed,kept):
    first=event['tick']
    stop=len(item['frames'])-1
    family=item['family']
    require(set(family)==set(FAMILY),'missing family member')
    rows={k:[] for k in FAMILY}
    ids={event[k if k!='child' else 'uid']:k for k in FAMILY}
    extra = _relay(item['op'])[1]
    for r in item['local']:
        require(set(r)==set(LOCAL) and all(type(v) is int for v in r.values()) and
                0<=r['site']<1024 and r['alive'] in (0,1) and r['uid'] in ids and
                r['fee']>=0 and bool(r['mate'])==bool(r['offspring']),'invalid local trace')
        who=ids[r['uid']]
        born=r['tick']==first and who=='child'
        reading = item['receipt']['sensor_'+who] if r['tick']==first and not born else r['energy']
        require((r['action']==-1 if born else 0<=r['action']<=6) and
                (r['sensor']==reading>0 if r['alive'] and not born else r['sensor']==-1),
                'action or sensor mismatch')
        if base=='rest' and who=='child' and not born and (not at or r['tick']==at):
            require(r['action']==0,'rest override failed')
        rows[who].append(r)
    barred={'no_mating':'child','no_mating_a':'a','no_mating_b':'b'}.get(base)
    if extra>0:
        barred='a' if extra==1 else 'b'
    for k in FAMILY:
        f=family[k]
        who=event['uid' if k=='child' else k]
        present=k!='child' or kept
        death=f['death_tick']
        count=f['offspring_count']
        mating=f['first_mating']
        require(f['uid']==who and f['present'] is present and
                f['survived'] is (present and death is None) and
                (death is None or present and first<death<=elapsed) and
                bool(death)==bool(f['death_causes']) and
                set(f['death_causes'])<={'energy','health','age'} and
                type(count) is int and 0<=count<=elapsed-first and bool(mating)==bool(count),
                'invalid family fate')
        if not present:
            require(not rows[k] and not mating,'target confused with recycled ID')
            continue
        if mating:
            require(first<mating['tick']<(death or elapsed+1) and 0<mating['mate']<mating['child']
                    and mating['mate']!=who and mating['child']>who,'invalid first mating')
        evidence=rows[k]
        require([r['tick'] for r in evidence]==list(range(first,min(stop,death or elapsed)+1))
                and all(r['alive']==int(r['tick']!=death) for r in evidence),'family history incomplete')
        r=evidence[0]
        if k=='child':
            require(r['energy']==30 and r['site']==event['site'] and not r['mate'],'newborn state')
        else:
            require(r['action']==0 and r['energy']==item['receipt']['after_'+k] and
                    r['mate']==(event['a' if k=='b' else 'b'] if kept else 0) and
                    r['offspring']==(event['uid'] if kept else 0),'event parent mismatch')
        later=[r for r in evidence[1:] if r['mate']]
        require(len(later)<=count and (len(later)==count or stop<min(elapsed,death or elapsed)),
                'offspring total drift')
        if later:
            r=later[0]
            require(mating==dict(tick=r['tick'],mate=r['mate'],child=r['offspring']),'mating mismatch')
        elif mating:
            require(mating['tick']>stop,'missing mating')
        if k==barred:
            require((not count if not at else not any(r['tick']==at for r in later)
                    and (not mating or mating['tick']!=at)),'mating restriction failed')
    if base=='rest':
        last=family['child']['death_tick'] or elapsed
        require(item['receipt']['forced']==(int(at<=last) if at else last-first),
                'wrong number of rest interventions')


def verify(item,start,seed,op,event,suffix=None):
    """Check a recorded arm without starting the native executable."""
    base,at=_request(seed,op,event,suffix)
    require(set(item)=={'op','target','suffix','branch','frames','receipt','family','local','bystanders'}
            and (item['op'],item['target'],item['suffix'])==(op,event,suffix),'changed request')
    kept=_receipt(item,event,base)
    sim.verify_arm(item['branch'],start,seed,0)
    result=sim.brief(item['branch'])
    t0=event['tick']
    frames=item['frames']
    require(t0<len(frames)==1+min(result['ticks'],t0+HORIZON),'incomplete frame sequence')
    n=start['census']['living']
    decisions=births=0
    for t,f in enumerate(frames):
        require(set(f)==set(FRAME) and all(type(v) is int and v>=0 for v in f.values()) and
                f['tick']==t and f['rich']<=f['living']<=512 and
                f['energy']>=59*f['rich']+f['living'] and
                f['living']==n+f['births']-f['deaths'] and
                2*f['births']<=n-f['deaths'],'invalid population history')
        if t:
            decisions+=n
            births+=f['births']
        else:
            require(not f['births'] and not f['deaths'],'changed entry')
        n=f['living']
        if t and (t%3600==0 or t==result['ticks']):
            row=item['branch']['rows'][(t-1)//3600]
            require((n,decisions,births)==tuple(int(row[k]) for k in ('active','decisions','births')),
                    'inconsistent frame totals')
            decisions=births=0
    _check_family(item,event,base,at,result['ticks'],kept)
    ids=item['bystanders']['uids']
    require(len(ids)==frames[t0-1]['living']-2 and ids==sorted(set(ids)) and
            all(0<u<event['uid'] and u not in (event['a'],event['b']) for u in ids),
            'incorrect bystander cohort')
    raw=_unpack(item)
    dead=set()
    for i,(code,e,site,mate,child) in enumerate(ROW.iter_unpack(raw)):
        slot=i%len(ids)
        if slot in dead:
            require(not (code or e or site or mate or child),'reused bystander ID')
            continue
        require(1<=code%8<=7 and code<16 and site<1024 and
                (not child and not mate or code==9 and 0<mate<child and ids[slot]<child),
                'invalid bystander action')
        if code<8:
            dead.add(slot)
        else:
            require(e>0,'nonpositive energy')
    return result


def _differences(sham,item,reference,at):
    ids=sham['bystanders']['uids']
    require(item['bystanders']['uids']==ids,'changed bystander cohort')
    start=item['target']['tick']
    delta=dict(first_action=None,first_life=None,first_reproduction=None,first_state=None)
    raw=_unpack(item)
    if at:
        before=(at-start)*len(ids)*ROW.size
        require(reference[:before]==raw[:before],'bystander change before one-tick probe')
    for i,(a,b) in enumerate(zip(ROW.iter_unpack(reference),ROW.iter_unpack(raw))):
        if a==b or not a[0] or not b[0]:
            continue
        def mark(key):
            if delta[key] is None:
                delta[key]=dict(tick=start+i//len(ids),uid=ids[i%len(ids)],
                                sham=_state(*a),arm=_state(*b))
        if a[0]%8!=b[0]%8:
            mark('first_action')
        if a[0]//8!=b[0]//8:
            mark('first_life')
        if a[3:]!=b[3:]:
            mark('first_reproduction')
        if a[1:3]!=b[1:3]:
            mark('first_state')
        if all(delta.values()):
            break
    return delta


def compare(screen,event):
    """Match verified arms to their same-suffix sham. Return first bystander differences."""
    require('sham' in screen,'missing sham')
    sham=screen['sham']
    t=event['tick']
    branch=sham['branch']
    seed=branch['seed']
    base=sham['frames'][t]
    reference=_unpack(sham)
    result={}
    for op,item in screen.items():
        name,at=_request(seed,op,event,sham['suffix'])
        require(item['target']==event and item['op']==op and item['suffix']==sham['suffix'] and
                item['branch']['seed']==item['branch']['field']==seed and
                item['branch']['rows'][0]['source_sha256']==branch['rows'][0]['source_sha256'],
                'unmatched controls')
        kept=_receipt(item,event,name)
        now=item['frames'][t]
        require(item['frames'][:t]==sham['frames'][:t],'event prehistory mismatch')
        # An extra capacity-limited commitment may otherwise replace the absent birth.
        require(kept or base['living']<512,'cannot isolate removal at capacity')
        shift=int(kept)-1
        richer=sum(item['receipt']['after_'+k]>=60 for k in ('a','b'))-sum(
                   sham['receipt']['after_'+k]>=60 for k in ('a','b'))
        require(now==dict(base,living=base['living']+shift,births=base['births']+shift,
                          energy=base['energy']+item['receipt']['external'],rich=base['rich']+richer),
                'event census or transfer mismatch')
        relay = _relay(op)[1]
        control=screen[name] if relay else sham
        if at:
            require(item['frames'][:at]==control['frames'][:at] and
                    [v for v in item['local'] if v['tick']<at]==
                    [v for v in control['local'] if v['tick']<at],'change before requested tick')
        if relay<0:
            require(item['frames'][:t+1]==control['frames'][:t+1], 'sensor edit changed event physics')
        if name in RELAY:
            role={'no_mating_a':'a','no_mating_b':'b'}.get(name,'child')
            participant=sham['family'][role]
            inert=(name=='rest' and not item['receipt']['changed']) or (
                    at and participant['death_tick'] and at>participant['death_tick'])
            if inert:
                require(all(item[k]==sham[k] for k in ('branch','frames','local','family','bystanders')),
                        'inactive intervention diverged')
        ref=_unpack(control) if relay else reference
        result[op]=_differences(control,item,ref,at)
        if relay: result[op]['relative_to']=name
    return result
