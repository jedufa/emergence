"""One cached W32 source, deterministic challenge traces and matched birth controls."""
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import tempfile

from prospect import build, sim
from baseline.engine import require, decode

HERE = Path(__file__).resolve().parent
KERNEL = Path('engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu')
OPS = ('trace', 'sham', 'cancel', 'reserve', 'extra')
FRAME = 'tick living energy births deaths rich'.split()
TARGET = 'tick uid a b site energy_a energy_b'.split()
BIRTH = TARGET + 'copies copy0 copy1 pedigree copies3600 pedigree3600'.split()
RECEIPT = 'hit committed next_id after_a after_b'.split()


def source_id():
    """Identity of the baseline, prospective entry driver and witness code."""
    material = [build.source_id().encode()]
    for path in (Path(__file__), HERE/'gate.hpp', HERE/'observer.hpp'):
        material.append(path.read_bytes())
    return build.sha(b'\0'.join(material))


def _replace(src, old, new):
    require(src.count(old) == 1, 'missing or ambiguous native hook '+old)
    return src.replace(old, new)


def _kernel(src):
    at = '        const std::uint64_t child_id = header[kNextAgentId];'
    src = _replace(src, at, at+'''
        auto& control=::witness_gate::request;
        const bool selected=control.match(tick,child_id,ids[leader],ids[parent_b],site,
                                          energy[leader],energy[parent_b]);
        if (selected && control.drop()) {
            if (control.op==::witness_gate::reserve) ++header[kNextAgentId];
            control.next_id=int(header[kNextAgentId]);
            continue;
        }''')
    at = '        header[kNextAgentId] = child_id + 1u;'
    return _replace(src, at, at+'''
        if (selected) {
            if (control.op==::witness_gate::extra) ++header[kNextAgentId];
            control.next_id=int(header[kNextAgentId]);
        }''')


def _driver():
    s = (build.ROOT/'prospect/native.cpp').read_text()
    s = '#include "gate.hpp"\n'+s
    mark = 'int main(int argc,char** argv){'
    s = _replace(s, mark, '#include "observer.hpp"\n'+mark)
    s = _replace(s, 'while(std::cin>>f>>request){', '''int until,operation;
    unsigned suffix;
    witness_gate::Birth event{};
    while(std::cin>>f>>request>>operation>>suffix>>until>>event.tick>>event.uid
                  >>event.a>>event.b>>event.site>>event.energy_a>>event.energy_b){
        if((request!=0 && request!=8) || operation<0 || operation>4 || until<0 || until>14400) return 7;
        witness_gate::request={operation,event};''')
    s = _replace(s, 'const Habitat field(f,interleaved,2,limit,60);',
                  'const FutureField field(f,suffix,event.tick);')
    s = _replace(s, 'Vote w(source,mode);','BirthWitness w(source,mode,until); w.frame(*copy,0);')
    return _replace(s, '        std::cout.flush();','        w.emit(*copy);')


def compile_exe(exe):
    """Compile in a private directory. No edits to baseline or survey files."""
    exe = Path(exe).resolve()
    exe.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=exe.parent) as temp:
        tmp = Path(temp)
        native = tmp/'native'
        shutil.copytree(build.BASE/'native',native)
        vote = native/build.VOTE.relative_to(build.BASE/'native')
        body, _ = vote.read_text().split('int main(int argc,char** argv)')
        (tmp/'vote_body.hpp').write_text(body)
        long = vote.parent.parent/'opening/long.cpp'
        long.write_text(_replace(long.read_text(),'const Habitat& env,','const auto& env,'))
        (native/KERNEL).write_text(_kernel((native/KERNEL).read_text()))
        (tmp/'worker.cpp').write_text(_driver())
        subprocess.run(['g++',*build.FLAGS,'-I',str(tmp),'-I',str(vote.parent),'-I',str(HERE),
                        str(tmp/'worker.cpp'),'-o',str(tmp/'worker')], check=True)
        (tmp/'worker').replace(exe)
    return source_id()


def _validate_request(field, mode, op, target, suffix, until):
    require(type(field) is int and 0<field<2**32 and type(mode) is int and mode in (0,8),
            'invalid field or mode')
    require(type(until) is int and 0<=until<=14400 and op in OPS, 'invalid operation or horizon')
    require(suffix is None or type(suffix) is int and 0<suffix<2**32, 'invalid suffix')
    if op=='trace':
        require(target is None and suffix is None, 'trace requires a single field and no target')
        return
    require(isinstance(target,dict) and set(TARGET)<=target.keys() and
            all(type(target[k]) is int and 0<=target[k]<2**31 for k in TARGET), 'invalid target')
    require(0<target['tick']<=14400 and 0<target['a']<target['b']<target['uid'] and
            target['site']<1024 and min(target['energy_a'],target['energy_b'])>=60, 'impossible birth')


def verify(r,start,field,mode,op='trace',target=None,suffix=None,until=3000):
    """Validate measurements, including exact requested birth and energy receipts."""
    _validate_request(field,mode,op,target,suffix,until)
    require(set(r)=={'op','target','suffix','until','branch','frames','births','receipt'}
            and (r['op'],r['target'],r['suffix'],r['until'])==(op,target,suffix,until),
            'witness request mismatch')
    sim.verify_arm(r['branch'],start,field,mode)
    result = sim.brief(r['branch'])
    require(len(r['frames'])==1+min(result['ticks'],until),'incomplete frame sequence')
    n=start['census']['living']
    decisions=births=0
    for t,f in enumerate(r['frames']):
        require(set(f)==set(FRAME) and all(type(v) is int and v>=0 for v in f.values()) and
                f['tick']==t and f['rich']<=f['living']<=512 and
                f['energy']>=60*f['rich']+f['living']-f['rich'], 'invalid census')
        if t:
            decisions+=n
            births+=f['births']
            require(f['deaths']<=n and 2*f['births']<=n-f['deaths'] and
                    f['living']==n+f['births']-f['deaths'],'invalid population change')
        else:
            require(f['living']==n and f['births']==f['deaths']==0,'entry census')
        n=f['living']
        if t and (t%3600==0 or t==result['ticks']):
            row=r['branch']['rows'][(t-1)//3600]
            require((n,decisions,births)==tuple(int(row[k]) for k in ('active','decisions','births')),
                    'frame totals disagree')
            decisions=births=0
    rec=r['receipt']
    require(set(rec)==set(RECEIPT) and all(type(v) is int for v in rec.values()), 'bad receipt')
    if op=='trace':
        require(not any(rec.values()),'unexpected treatment')
        by_tick=Counter()
        prev=None
        for b in r['births']:
            require(set(b)==set(BIRTH) and all(type(v) is int and v>=0 for v in b.values()),'birth row')
            _validate_request(field,mode,'sham',b,None,until)
            require(b['tick']<len(r['frames']) and (prev is None or
                    (b['tick']>=prev['tick'] and b['uid']==prev['uid']+1)), 'birth order')
            require(b['copies']==b['copy0']+b['copy1']<=2*b['pedigree']<=2*result['end']
                    and b['copies3600']<=2*b['pedigree3600']<=2*result['active'][0]
                    and (b['tick']<=3600 or not b['pedigree3600']), 'invalid ancestry')
            by_tick[b['tick']]+=1
            prev=b
        require(all(by_tick[t]==f['births'] for t,f in enumerate(r['frames'])),'births missing')
    else:
        kept=op in ('sham','extra')
        next_id=target['uid']+{'cancel':0,'reserve':1,'sham':1,'extra':2}[op]
        require(not r['births'] and rec==dict(hit=1,committed=int(kept),next_id=next_id,
                after_a=target['energy_a']-15*kept,after_b=target['energy_b']-15*kept),
                'unconfirmed birth, ID or parent balances')
    return result


class Witness(sim.Session):
    """Use as a context manager. One reconstructed source serves arbitrary branches."""
    def measure(self,field,mode,op='trace',target=None,suffix=None,until=3000):
        _validate_request(field,mode,op,target,suffix,until)
        require(self.start['census']['living'],'extinct origin')
        vals = [target[k] for k in TARGET] if target else [0]*len(TARGET)
        self.send(' '.join(map(str,[field,mode,OPS.index(op),suffix or 0,until,*vals])))
        rows = [decode(self.line(),self.start) for _ in range(4)]
        header,nf,nb,*receipt=self.line().split(',')
        require(header=='WITNESS' and int(nf)<=until+1 and int(nb)<=until*256,'bad native response')
        def read(code,n,keys):
            for _ in range(int(n)):
                head,*vals=self.line().split(',')
                require(head==code,'wrong observation')
                yield dict(zip(keys,map(int,vals),strict=True))
        frames=list(read('F',nf,FRAME))
        births=list(read('B',nb,BIRTH))
        require(self.line()=='DONE','incomplete branch')
        obj=dict(op=op,target=dict(target) if target else None,suffix=suffix,until=until,
                 branch=dict(seed=self.seed,field=field,mode=mode,rows=rows),
                 frames=frames,births=births,receipt=dict(zip(RECEIPT,map(int,receipt),strict=True)))
        verify(obj,self.start,field,mode,op,target,suffix,until)
        return obj
