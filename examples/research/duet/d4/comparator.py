"""Selected-circuit intervention plus census of every geometry entrant."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from
import subprocess
import time

from . import audit, feedback, run as r
from .subjects_audit import decode, length, sign

SEED = '1141044428'
ARMS = ('replay','without_gain','row_without_gain','other_without_gain','silent_row','only_row')
COLS = [*audit.COLS,'carriers','eligible','delta','altered']
PHASE = ('tick','active','nonempty','subtract','directional')


def circuit(b, n):
    if n<2 or b[9] or b[21] or not b[10] or sign(b[10])!=-sign(b[0])*sign(b[19]):
        return 0
    return 1+int((b[17]-b[12])*sign(b[10])>0)


def census(data, source):
    rows = []
    example = None
    r.require(r.digest(data/'structure.csv') == r.digest(source/'structure.csv'), 'geometry results')
    for x in audit.rows(data/'structure.csv'):
        if not int(x['entry_active']):
            continue
        path = source/(x['seed']+'-'+x['layout'])
        frame = (path/'entry').read_bytes()
        prior = (path/'entry.prior').read_bytes()
        r.require(sha256(frame).hexdigest()==x['entry_sha256'] and
                  sha256(prior).hexdigest()==x['entry_prior_sha256'], 'entry state')
        counts = [0,0,0]
        roster = decode(frame)
        r.require(len(roster)==int(x['entry_active']), 'census')
        pos = 0
        for j,(b,h,last) in roster.items():
            n = len(h)
            uid,age = unpack_from('<Qi',prior,pos)
            pos += 12
            records = [unpack_from(f'<{n+1}i',prior,pos+i*4*(n+1)) for i in range(min(age,7))]
            pos += 4*(n+1)*min(age,7)
            r.require(uid==unpack_from('<Q',frame,32000+j*8)[0] and
                      age==unpack_from('<H',frame,26816+j*2)[0], 'UID or age')
            kind = circuit(b,n)
            counts[0] += n>0
            counts[1] += kind>0
            counts[2] += kind==2
            def clip(v):
                return max(-1023,min(1023,v))
            if kind:
                old = records[1][0] if age>=2 else 0
                r.require(h[:2]==[clip(sign(b[0])*last),clip(sign(b[10])*(last-clip(old)))],
                          'direct comparator')
            if x['seed']==SEED and x['layout']=='rotating_scattered' and uid==173268:
                r.require(kind==2 and records[0][0]==last and age>=2, 'selected carrier')
                pre = records[0][1:]
                def readout(energy):
                    state = [clip(sign(b[length(i)])*energy + sum(
                        sign(b[length(i)+9+2*k])*pre[k] for k in range(i+1))) for i in range(n)]
                    scores = [96*sum(sign(state[i])*b[length(i)+2+a] for i in range(n)) for a in range(7)]
                    return dict(reading=energy, state=state, motor=scores)
                factual = readout(last)
                r.require(factual['state']==h, 'private arithmetic')
                example = dict(seed=x['seed'], uid=uid, slot=j, age=age, previous=records[1][0],
                               inputs=b, pre=list(pre), factual=factual, omitted=readout(last-7))
        r.require(pos==len(prior), 'trailing state')
        rows.append(dict(seed=x['seed'], layout=x['layout'], active=len(roster),
                         nonempty=counts[0], subtract=counts[1], directional=counts[2]))
    return rows, example


def reproduce(work, mode, root):
    dest = work/mode
    start = time.monotonic()
    exe = r.build(dest, mode, 'comparator.cpp')
    launch = time.monotonic()
    with (dest/'errors').open('xb') as err:
        raw = subprocess.check_output([exe,dest,root['seed'],root['field'],'3'],stderr=err,timeout=720)
    (dest/'output').write_bytes(raw)
    for name in ('prefix','entry','entry.prior'):
        r.require(r.digest(dest/name)==root[name.replace('.', '_')+'_sha256'], 'entry mismatch')
    phases, branches = [], []
    for line in raw.decode('ascii').splitlines():
        task, *tail = line.split()
        if task=='phase':
            phases.append(dict(zip(PHASE,map(int,tail),strict=True)))
        else:
            r.require(task=='case', 'counter label')
            s,i,*values = map(int,tail)
            frame = dest/f'{s}-{i}'
            branches.append(dict(seed=SEED, field=root['field'], shift=s, trial=ARMS[i],
                **dict(zip(COLS,values,strict=True)), sha256=r.digest(frame),
                prior=r.digest(frame.with_suffix('.prior'))))
    return phases, branches, dict(binary=r.digest(exe),sources=r.digest(exe.with_suffix('.sources')),
                                  build=launch-start, elapsed=time.monotonic()-launch)


def check(parent, folder):
    receipt = json.loads((folder/'receipt.json').read_text())
    for name, digest in receipt['evidence'].items():
        r.require(r.digest(folder/name)==digest, 'evidence drift')
    r.require(receipt['parent']==r.digest(parent/'feedback/feedback.csv')
              and receipt['design']==r.digest(r.HERE/'COMPARATOR.md'), 'comparison provenance')
    controls = {(x['shift'],x['trial']):x for x in audit.rows(parent/'feedback/feedback.csv') if x['seed']==SEED}
    for s in ('0','1'):
        x = controls[s,'without_gain']
        r.require([int(x[k]) for k in ('first','uid','before','after','amount')]==[0,173268,5,0,7],
                  'chosen action')
    for cohort in r.COHORTS:
        roots = audit.rows(r.HERE/'data'/cohort/'structure/structure.csv')
        counts = audit.rows(folder/(cohort+'.csv'))
        r.require([(x['seed'], x['layout'], x['active']) for x in counts] ==
                  [(x['seed'], x['layout'], x['entry_active']) for x in roots if int(x['entry_active'])],
                  'entrant completeness')
        for x in counts:
            r.require(0<=int(x['directional'])<=int(x['subtract'])<=int(x['nonempty'])<=int(x['active']),
                      'nested counts')
    phases = audit.rows(folder/'development.csv')
    r.require([int(x['tick']) for x in phases]==list(range(0,57601,2400)), 'development intervals')
    final, = [x for x in counts if x['seed']==SEED and x['layout']=='rotating_scattered']
    r.require(all(final[k]==phases[-1][k] for k in PHASE[1:]), 'Python and native census disagree')
    rows = audit.rows(folder/'interventions.csv')
    for (s,t), x in zip([(s,t) for s in ('0','1') for t in ARMS],rows,strict=True):
        r.require((x['seed'],x['shift'],x['trial'])==(SEED,s,t), 'contrast order')
        audit.check_history(dict(x, test='challenge',status='observed'),dict(at4800=1))
        if t in ARMS[:2]:
            r.require(all(x[k]==controls[s,t][k] for k in (*audit.COLS,'sha256','prior','altered')),
                      'independent control')
    return {t:[int(x['active']) for x in rows if x['trial']==t] for t in ARMS}


def run(pilot,discovery,work):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    parent = r.HERE/'data/discovery'
    feedback.check(parent,'discovery',parent/'feedback')
    work.mkdir(parents=True)
    for cohort,source in zip(r.COHORTS,(pilot,discovery),strict=True):
        counts, example = census(r.HERE/'data'/cohort/'structure',source)
        r.table(work/(cohort+'.csv'),counts)
    r.require(example is not None, 'selected UID')
    r.emit(work/'carrier.json',example)
    root, = [x for x in feedback.inputs(parent,'discovery') if x['seed']==SEED]
    with ThreadPoolExecutor(2) as pool:
        a,b = list(pool.map(lambda mode: reproduce(work,mode,root),('main','alt')))
    r.require(a[:2]==b[:2], 'build disagreement')
    r.table(work/'development.csv',a[0])
    r.table(work/'interventions.csv',a[1])
    r.emit(work/'receipt.json',dict(main=a[2],alt=b[2],driver=r.digest(Path(__file__)),
           design=r.digest(r.HERE/'COMPARATOR.md'),parent=r.digest(parent/'feedback/feedback.csv'),
           evidence={p.name:r.digest(p) for p in sorted(work.iterdir()) if p.is_file()}))
    r.emit(work/'audit.json',check(parent,work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('pilot','discovery','work'):
        cli.add_argument(name,type=Path)
    a = cli.parse_args()
    run(a.pilot,a.discovery,a.work.resolve())
