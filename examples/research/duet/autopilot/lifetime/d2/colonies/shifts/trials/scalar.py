"""Independent decision-by-decision reconstruction of the closed-loop trial.

The native path is the unchanged C++ driver with its ordinary Python adapters.
The reference below reads the census text, decodes bits and generates the hidden
food, charges, actions, feedback and interventions separately.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import tempfile

from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.trials import score, tapes, rivals

SEEDS = (80150209,39999149)
SCHEDULES = ('balanced','independent')
CONDITIONS = ('change','fixed','rapid')
ARMS = ('full','recent','clear','false','sham')
FIXED = ('hold','flip','reset0','reset1','coin')
BALANCE = ((-1,0),(-1,1),(1,0),(1,1))
CORE = 'survived net alive seen right costs losses'.split()
KEYS = CORE + [f'{field}{phase}' for phase in range(3) for field in ('return','hit','late')]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def food(setting, block, condition):
    """Compute parity from the absolute block, never from a previous tape column."""
    sign, mode = BALANCE[setting]
    reversed_gaps = block*mode
    if condition == 'change':
        # The second set of 16 gaps has the opposite effect.
        reversed_gaps += min(max(block-16,0),16)
    elif condition == 'rapid':
        reversed_gaps += block//2
    else:
        require(condition == 'fixed', 'condition')
    return sign * (-1 if reversed_gaps%2 else 1)


def generate(seed, schedule, condition):
    """Reconstruct all three random streams, then independently apply the signs."""
    stream = seed + (1000000 if schedule=='independent' else 0)
    rng = Random(stream)
    coins = Random(stream+60000000)
    false_maps = [j%4 for j in range(16)]
    Random(stream+90000000).shuffle(false_maps)
    require(Counter(false_maps)==dict.fromkeys(range(4),4), 'decoy assignment')
    out = []
    for decoy in false_maps:
        sizes = [6]+[rng.choice((2,4,6,8)) for _ in range(48)]
        cues = []
        for n in sizes:
            block=[]
            while len(block)<n:
                c = 2*rng.randrange(2)-1
                block.append(c)
                if schedule=='balanced':
                    block.append(-c)
            cues.append(block)
        coin = [coins.choice((0,1)) for _ in range(48)]
        quartet=[]
        for setting in range(4):
            path = []
            for j,block in enumerate(cues):
                if j:
                    path.append((0,0,0,coin[j-1],-1))
                true = food(setting,j,condition)
                false = food(decoy,j,condition)
                for k, cue in enumerate(block):
                    path.append((cue,int(cue==true),int(cue==false),0,j-1 if k==0 else -1))
            require([r[4] for r in path if r[4]>=0]==list(range(48)), 'missing return')
            quartet.append(tuple(path))
        for step in zip(*quartet, strict=True):
            require(sum(r[1] for r in step)==2*abs(step[0][0]), 'incorrect within-quartet balance')
            require(len({(r[0],r[2],r[3],r[4]) for r in step})==1, 'decoy or cue depends on truth')
        out.extend(quartet)
    return out


def declarations():
    fixed = {name+str(start):(name,start) for name in FIXED for start in range(2)}
    fixed['take0'] = ('take',0)
    extra = {name+str(start):(name,start) for name in ('update','odd') for start in range(4)}
    return fixed,extra


def reference(start):
    """A four-state tracker. Give the unobservable rises arbitrary destinations."""
    code=0
    for i in range(4):
        pref = (start+i)%4
        low, high = (pref%2), (pref//2)
        for column in range(3):
            eat = int(column==2*low)
            locus = 3*i+column
            code |= eat << locus
            if column==1:
                child = (2*high + (low^high) - start)%4
            elif eat:
                child = (3-pref-start)%4
            else:
                child = i
            gain = i if eat else 3-i
            code |= (child+4*gain) << (12+4*locus)
    return code


def specimens():
    """First occupied draw in each of the six discovery arms, without qualification."""
    selected = {}
    for file in sorted((score.HERE.parent/'ledger').glob('*.txt')):
        for line in file.read_text().splitlines():
            fields = line.split(maxsplit=18)
            if fields[3]!='65536' or fields[5]=='0':
                continue
            pool,q,enabled = map(int, fields[:3])
            key = q, enabled
            selected.setdefault(key,(pool, int(fields[17],16)))
        if len(selected)==6:
            break
    require(set(selected)=={(r,b) for r in (0,1,8) for b in (0,1)}, 'missing cohort')
    models = {f'sample_{q}_{e}_{i}':(g,e) for (q,e),(i,g) in sorted(selected.items())}
    models.update({f'exact{j}':(reference(j),1) for j in range(4)})
    models.update(rest=(0,1), harmful_blank=(4095,1))
    return models


def reader(g, active):
    """Decode by successive division in base 8 and 4, including dormant destinations."""
    limit = 4 if active else 2
    act = [(g // (8**state))%8 for state in range(4)]
    require(0<=g<2**60 and all(row not in (2,5) for row in act), 'invalid genome')
    destinations = g//4096
    edges = []
    for state,row in enumerate(act):
        for cue in range(3):
            eat = (row//(2**cue))%2
            no, yes = destinations%4, (destinations//4)%4
            destinations //= 16
            edges.append((eat,no%limit,yes%limit))
    return edges


def measure(cases, arm, machine=None, rival=None, trace=None):
    """Signed inputs are visible. Quality enters only costs and the post-action rise."""
    total = dict.fromkeys(KEYS,0)
    shadow = Counter()
    if rival is not None:
        rule, start = rival
    for path in cases:
        state, energy, gap = 0,64,-1
        history = []
        if rival is not None:
            pref, mode, parity = (1 if start%2 else -1), start//2, 0
        for cue,pays,decoy,coin,marker in path:
            if rival is not None:
                take = int(bool(cue) and (rule=='take' or cue==pref))
            else:
                if arm=='recent':
                    state = 0
                    for observed,rose in history:
                        act,stay,gain = machine[3*state+1+observed]
                        if rose and not act:
                            shadow['incompatible'] += 1
                            shadow['different_target'] += gain != stay
                        state = gain if rose else stay
                take,stay,gain = machine[3*state+1+cue]

            # Physical consequences always use the offered food, even on a false signal.
            old = energy
            energy -= 1
            if take:
                energy += 7 if pays else -9
            total['alive'] += 1
            total['costs'] += 1+take
            total['losses'] += bool(take and not pays)
            if cue:
                hit = int(take==pays)
                total['seen'] += 1
                total['right'] += hit
                if marker>=0:
                    require(marker==gap,'wrong return')
                    phase = str(gap//16)
                    total['return'+phase] += 1
                    total['hit'+phase] += hit
                    if gap%16>=8:
                        total['late'+phase] += hit
            else:
                gap += 1
            if trace is not None:
                if rival is None:
                    observed_state = state
                elif rule=='take':
                    observed_state = 0
                else:
                    logical = int(pref>0) + 2*mode + (4*parity if rule=='odd' else 0)
                    observed_state = logical ^ start
                notified = bool(energy>0 and ((take and decoy) if arm=='false' else energy>old))
                trace.append(16*observed_state + 8*(energy<=0) + 4*notified + 2*(energy>old) + take)
            if energy<=0:
                shadow['terminal_return'] += marker>=0
                shadow['terminal_blank'] += not cue
                break
            if rival is not None:
                if not cue:
                    if rule=='flip' or (rule=='coin' and coin) or (rule in ('odd','update') and mode):
                        pref = -pref
                    if rule in ('reset0','reset1'):
                        pref = -1 if rule=='reset0' else 1
                    parity = 1-parity
                elif take and rule!='take':
                    if energy<old:
                        pref = -pref
                        if rule=='update' or (rule=='odd' and parity):
                            mode = 1-mode
                    parity = 0
            else:
                rose = (bool(take) and bool(decoy)) if arm=='false' else (energy>old)
                require(not rose or (take and cue), 'unearned gain')
                state = gain if rose else stay
                if not cue and arm=='clear':
                    state = 0
                if arm=='recent':
                    history = history[-1:]+[(cue,rose)]
        total['net'] += energy-64
        total['survived'] += int(energy>0)
    return total,shadow


def threshold(group,controls):
    """Compute every comparison separately with scheduled denominators throughout."""
    fixed,_ = declarations()
    reference_rows = [controls[k] for k in fixed] + [group['recent'],group['false']]
    margins = []
    g = group['full']
    for phase in ('1','2'):
        margins.append(min(g['hit'+phase]-r['hit'+phase] for r in reference_rows))
    late = min(g['late1'],g['late2'])
    net = min(g['net']-r['net'] for r in reference_rows)
    return dict(passed=bool(all(d>=103 for d in margins) and late>=257 and net>=1),
                margins=margins,late=late,net=net)


def recent_caps(cases):
    """Data-independent upper bounds using only the actual cue order.

    In one quartet, align the two settings in which the final signed
    cue of a block pays. A harmful first cue, two consecutive harmful
    cues, or identical starts erase any possible incoming difference
    between them. The final rise is then shared. The two settings where
    the final cue was harmful share no rise automatically. A bound of
    three for the quartet requires all three erasing conditions absent.
    """
    cap = {code+str(j):baseline for code,baseline in (('hit',512),('late',256))
           for j in range(3)}
    require(len(cases)==64, 'wrong quartet count')
    for index in range(0,64,4):
        blocks=[[]]
        for cue,*_ in cases[index]:
            if cue:
                blocks[-1].append(cue)
            else:
                blocks.append([])
        require(len(blocks)==49 and all(blocks),'blocks')
        for gap,block in enumerate(blocks[:-1]):
            if gap==0 or block[0]!=block[-1]:
                continue
            harmful=-block[-1]
            if any(a==b==harmful for a,b in zip(block,block[1:])):
                continue
            phase=str(gap//16)
            cap['hit'+phase]+=1
            if gap%16>=8:
                cap['late'+phase]+=1
    return cap


def limits(group, signed, caps):
    """Information bounds with quartet-wide scheduled denominators.

    A common decoy cannot convey the private sign. Clearing wipes all
    information before the next return. In recent-only, the two settings
    where the preceding cue was harmful share the same last two rises
    (zero, zero) and need opposite actions on this return.
    """
    for arm, maximum in (('false',512),('clear',512),('recent',768)):
        item=group[arm]
        for j in ('0','1','2'):
            hits,late=item['hit'+j],item['late'+j]
            require(hits<=maximum and late<=maximum//2, 'quartet information bound')
            if arm=='recent':
                require(hits<=caps['hit'+j] and late<=caps['late'+j], 'cue-order bound')
            if item['survived']==64 and arm!='recent':
                require(hits==maximum and late==maximum//2,'unsaturated matched control')
        if arm=='false':
            require(item['right']*2<=signed, 'false signal predicts hidden law')
            if item['survived']==64:
                require(item['right']*2==signed, 'unbalanced decoy')


def observer(work):
    """Build a throwaway copy emitting one byte per decision, including fatal ones.

    Read only pre-choice state, action, physical energy direction, supplied
    feedback and the death flag. Every count must match the ordinary driver.
    """
    raw = (score.HERE/'assay.cpp').read_text()
    trace = work/'events.bin'
    source = work/'observe.cpp'
    target = work/'observe'
    prefix = '#include <fstream>\nstd::ofstream stream(' + json.dumps(str(trace)) + ',std::ios::binary);\n'
    edits = (
        ('if(energy<=0) break;',
         'assert(s>=0 && s<8); if(energy<=0) { stream.put(char(16*s+8+2*(net>0)+gather)); break; }'),
        ('s=row.next[rise];',
         'stream.put(char(16*s+4*rise+2*(net>0)+gather)); s=row.next[rise];'))
    for was,now in edits:
        require(raw.count(was)==1,'native observer anchor drift')
        raw=raw.replace(was,now)
    source.write_text(prefix+raw)
    subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O2',str(source),'-o',str(target)],
                   check=True,timeout=120)
    return target,trace


def check_one(exe, diagnostic, models, seed, schedule, condition):
    cases=generate(seed,schedule,condition)
    original=list(tapes.generate(schedule,seed,condition))
    require(original==cases, 'tape disagreement')
    m = {name:rivals.evolved(g,enabled) for name,(g,enabled) in models.items()}
    measured,refs,digest = score.evaluate(exe,original,m)
    instrumented, path = diagnostic
    require(score.evaluate(instrumented,original,m)==(measured,refs,digest),'observer effect')
    trace = bytearray()
    fixed,adaptive = declarations()
    specs = {**fixed,**adaptive}
    require(set(refs)==set(specs),'baseline coverage')
    for key in refs:
        expected,_=measure(cases,'full',rival=specs[key],trace=trace)
        require(expected==refs[key], f'rival {key} mismatch')
    signed=sum(c!=0 for path in cases for c,*_ in path)
    caps=recent_caps(cases)
    descriptions = {}
    checks=Counter()
    for name,(genome,active) in models.items():
        table = reader(genome,active)
        group={}
        for arm in ARMS:
            expected,shadow=measure(cases,arm,table,trace=trace)
            require(expected==measured[name][arm],f'{name} {arm} mismatch')
            checks.update(shadow)
            group[arm]=expected
        limits(group,signed,caps)
        if name.startswith('exact'):
            require(group['full']==refs['update'+name[-1]],'tracker mismatch')
        gate=threshold(group,refs)
        require(gate==score.gates(measured[name],refs),'gate discrepancy')
        descriptions[name]=gate['passed']
    require(measured['rest']['full']['net']==-64*64 and
            measured['rest']['full']['alive']==64*64 and
            measured['rest']['full']['survived']==0,'rest death')
    require(path.read_bytes()==trace,'decision transcript mismatch')
    return dict(tape_sha256=digest, lives=len(cases), offered=sum(map(len,cases)),
                events=len(trace), event_sha256=sha256(trace).hexdigest(), recent_caps=caps,
                threshold=descriptions, diagnostics=dict(checks))


def report():
    models=specimens()
    results = {}
    with tempfile.TemporaryDirectory() as work:
        exe=score.build(Path(work))
        diagnostic=observer(Path(work))
        for seed in SEEDS:
            for condition in CONDITIONS:
                for schedule in SCHEDULES:
                    key=f'{seed}_{condition}_{schedule}'
                    results[key]=check_one(exe,diagnostic,models,seed,schedule,condition)
    return dict(models={k:[format(g,'x'),m] for k,(g,m) in models.items()}, results=results)


if __name__=='__main__':
    print(json.dumps(report(),indent=2,sort_keys=True))
