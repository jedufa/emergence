"""Behavioral checks, unrestricted confirmation and the fixed-rule control."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import ceil
from random import Random

from ...theory import exact
from ...theory.rules import check
from .. import analysis as base
from .run import HERE,ledger,primary


def differ(a,b,fixed):
    """Product observer. With fixed=False, compare all signed-only histories."""
    if fixed:
        pending = [(0,0,s,m,False) for s,m in product((-1,1),(0,1))]
    else:
        pending = [(i,i,0,0,False) for i in range(4)]
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        x,y,sign,mode,allow = node
        for c in ((-1,0,1) if allow else (-1,1)):
            u = (a>>(3*x+1+c))&1
            v = (b>>(3*y+1+c))&1
            if u!=v:
                return True
            after = -sign if c==0 and mode else sign
            outcomes = (int(u and c==sign),) if fixed else range(1+u)
            for rose in outcomes:
                pending.append((exact.destination(a,x,c,rose),exact.destination(b,y,c,rose),
                                after,mode,bool(c and fixed)))
    return False


def mechanism(a,b):
    """Apply the registered row/sign test literally, including blank action rows."""
    bit = (a^b).bit_length()-1
    if bit<12:
        return 'within'
    j = (bit-12)//4
    if j%3==1:
        return 'gap'
    offset = bit-bit%2
    s,t = (a>>offset)&3,(b>>offset)&3
    return 'within' if exact.rows_of(a)[s]!=exact.rows_of(b)[t] else 'gap'


def unrestricted(data,i):
    check(data[:3]==ledger(i),f'unrestricted ledger {i}')
    r = dict(zip(base.FIELDS,map(int,data[3].split()),strict=True))
    check(r['id']==i, 'unrestricted id')
    values = data[2].split()
    r.update(terminal=int(values[5]),all_births=int(values[6]),parent_class=None,bit=None,
             post_size=None,other_switches=None,complete=None,sibling_complete=None)
    if not r['entrant']:
        check(all(r[k]==(-1 if k=='slot' else 0) for k in base.FIELDS[1:])
              and not data[4].strip(), 'absent entrant')
        return r
    a,b = r['parent_word'],r['mutant_word']
    level = exact.classify(a)
    check(level<2 and exact.classify(b)==2 and (a^b).bit_count()==1,'candidate')
    check((exact.first_error(a) is None)==(level==1),'fixed classification')
    check(not any(exact.universal(a,z) for z in range(4))
          and any(exact.universal(b,z) for z in range(4)),'switch observer')
    check(0<r['parent']<r['entrant']<=256+r['all_births'],'birth order')
    r.update(parent_class=level,bit=(a^b).bit_length()-1,complete=int(base.verify_life(r)))
    if r['sibling']:
        check(r['parent']<r['sibling']<r['entrant'] and r['sibling_tick']<r['tick'],
              'sibling order')
        r['sibling_complete']=int(base.verify_life(r,'sibling_'))
    else:
        check(not any(r[k] for k in base.FIELDS if k.startswith('sibling_')), 'missing sibling')
    if r['slot']==-1:
        check(r['end']==r['tick'] and not data[4].strip(), 'immediate loss')
        return r
    raw = list(map(int,data[4].split()))
    check(len(raw)==256*6 and 0<=r['slot']<256 and r['end']!=r['tick'], 'slot')
    pop = [raw[j:j+6] for j in range(0,len(raw),6)]
    check(pop[r['slot']]==[b,r['sign'],r['mode'],0,64,0], 'anchor differs')
    live = [x for x in pop if x[4]>0]
    r.update(post_size=len(live),other_switches=sum(exact.classify(x[0])==2 for x in live)-1)
    return r


def fixed_scores(lines,r):
    totals = Counter()
    for data,key in zip(lines,product(range(8),range(4)),strict=True):
        i,k,s,q,*raw = data
        check(i==r['id'] and (k,s)==key and q==0,'fixed tape order')
        a,b = (base.score(v,r['slot']==-1) for v in (raw[:6],raw[6:]))
        totals.update(pairs=1,unequal=int(a!=b),unequal_births=int(a[0]!=b[0]),
                      unequal_family=int(a[5]!=b[5]),unequal_turns=int(a[6]!=b[6]),
                      exact_births=a[0],copy_births=b[0],exact_family=a[5],copy_family=b[5])
    return dict(totals)


def read(work,original,fresh):
    name = 'new' if fresh else 'old'
    folder = work if fresh else original
    assignments,rows,fixed = [],[],[]
    digests = {k:sha256() for k in ('capture','all','control')}
    for ids in primary.chunks(4):
        batch = f'-{ids[0]}.txt'
        capture = (folder/('capture'+batch)).read_bytes()
        panel = (work/(name+batch)).read_bytes()
        isolate = (work/('direct-'+name+batch)).read_bytes()
        for label,payload in zip(digests,(capture,panel,isolate),strict=True):
            digests[label].update(payload)
        data = capture.splitlines(keepends=True)
        check(len(data)==5*len(ids),'batch length')
        if not fresh:
            prior = b''.join(s for s in panel.splitlines(keepends=True) if s.split()[3]!=b'0')
            check(prior==(original/('contest'+batch)).read_bytes(), 'original paired future changed')
        events = defaultdict(list)
        for tag,payload in [('base',panel),('controlled',isolate)]:
            for record in payload.splitlines():
                values = list(map(int,record.split()))
                i,_,_,q = values[:4]
                check(i in ids and len(values)==16 and q in (0,1,8),'panel')
                if tag=='controlled':
                    check(q==0,'control rate')
                events[i,tag if q==0 else 'main'].append(values)
        for j,i in enumerate(ids):
            section = data[5*j:5*j+5]
            r = unrestricted(section,i) if fresh else base.anchor(section,i)
            assignments.append(r)
            rows.extend(base.summarize(r,events[i,'main']))
            if not r['entrant']:
                check(not events[i,'base'] and not events[i,'controlled'],'no entry')
                continue
            a,b = r['parent_word'],r['mutant_word']
            item = dict(scheme=name,id=i,parent_class=r['parent_class'],group=mechanism(a,b),
                        signed_diff=int(differ(a,b,False)),fixed_diff=int(differ(a,b,True)),
                        **fixed_scores(events[i,'base'],r))
            if r['parent_class']==1:
                extra = fixed_scores(events[i,'controlled'],r)
                for plain,control in zip(events[i,'base'],events[i,'controlled'],strict=True):
                    check(plain[10:]==control[10:],'unchanged parent outcomes drifted')
            else:
                check(not events[i,'controlled'],'unexpected transmission test')
                extra = dict.fromkeys(('pairs','unequal','unequal_births','unequal_family',
                                      'unequal_turns','exact_births','copy_births',
                                      'exact_family','copy_family'))
            item.update({'control_'+k:v for k,v in extra.items()})
            fixed.append(item)
    assignments.sort(key=lambda r:r['id'])
    rows.sort(key=lambda r:(r['id'],r['q'],r['starts']))
    fixed.sort(key=lambda r:r['id'])
    if not fresh:
        check(base.tsv(assignments)==(primary.HERE/'origins.tsv').read_bytes(), 'original origins')
        check(base.tsv(rows)==(primary.HERE/'outcomes.tsv').read_bytes(), 'original panel')
    return assignments,rows,fixed,{k:v.hexdigest() for k,v in digests.items()}


def split(groups):
    out = {}
    for j,key in enumerate(('within','gap')):
        if groups[key]:
            out[key] = base.intervals({'effect':groups[key]},seed=301845+j)['effect']
    if not groups['within'] or not groups['gap']:
        return out
    def draw(random,array):
        return sum(random.choices(array,k=len(array)))/len(array)
    a,b = groups['within'],groups['gap']
    rng = Random(8298351)
    diffs = sorted(draw(rng,a)-draw(rng,b) for _ in range(base.REPEATS))
    out['difference']=dict(estimate=round(sum(a)/len(a)-sum(b)/len(b),7),
                           low=round(diffs[ceil(base.REPEATS*.025)-1],7),
                           high=round(diffs[ceil(base.REPEATS*.975)-1],7))
    return out


def describe(rows,fixed):
    clean = [r for r in fixed if r['parent_class']==1]
    result = dict(entries=len(fixed),fixed_parents=len(clean),
                  observer_disagreement=sum(r['fixed_diff'] for r in clean),
                  signed_disagreement=sum((r['group']=='within')!=r['signed_diff'] for r in fixed))
    for k in ('pairs','unequal','unequal_births','unequal_family','unequal_turns',
              'exact_births','copy_births','exact_family','copy_family'):
        for prefix in ('','control_'):
            result[prefix+k]=sum(r[prefix+k] for r in clean)
    if clean:
        result['fixed_clean']=base.intervals(
            {'births':[(r['exact_births']-r['copy_births'])/r['pairs'] for r in clean]})
    result['fixed_all']=base.intervals(
        {'births':[(r['exact_births']-r['copy_births'])/r['pairs'] for r in fixed]})
    by_id = {r['id']:r for r in fixed}
    for rate in (1,8):
        groups=defaultdict(list)
        behavior=defaultdict(list)
        for r in rows:
            if r['q']==rate and r['starts']=='balanced':
                info=by_id[r['id']]
                effect=(r['exact_births']-r['copy_births'])/r['pairs']
                groups[info['group']].append(effect)
                behavior['within' if info['signed_diff'] else 'gap'].append(effect)
        result[f'by_edit_{rate}']=split(groups)
        if result['signed_disagreement']:
            result[f'by_signed_behavior_{rate}']=split(behavior)
    return result


def report(work,original,write):
    assigned,rows,fixed,digest = read(work,original,True)
    _,old,prior,prior_digest = read(work,original,False)
    results = dict(unrestricted=base.summary(assigned,rows,digest),
                   duplicated_digest=prior_digest,duplicated_controls=describe(old,prior),
                   unrestricted_controls=describe(rows,fixed))
    outputs = {'results.json':(json.dumps(results,indent=2)+'\n').encode(),
               'origins.tsv':base.tsv(assigned),'outcomes.tsv':base.tsv(rows),
               'fixed.tsv':base.tsv(prior+fixed)}
    for name,payload in outputs.items():
        path=HERE/name
        if write:
            path.write_bytes(payload)
        else:
            check(path.read_bytes()==payload, f'{name} differs')
        print(name,len(payload),sha256(payload).hexdigest())
