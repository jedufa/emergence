"""Audit captures and summarize paired contrasts without treating tapes as origins."""
from collections import Counter, defaultdict
from csv import DictWriter, QUOTE_ALL
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from math import ceil
from random import Random

from ..theory import exact
from ..theory.rules import check
from .run import HERE,ORIGIN,chunks,ledger
from .audit import check_tape

FIELDS = ('id entrant parent sibling slot sign mode parent_word mutant_word tick '
          'end reason births sibling_tick sibling_end sibling_reason sibling_births').split()
METRICS = 'births any_birth death displaced alive family turns'.split()
RATES = (1,8)
TAPES = 8
HORIZON = 128
REPEATS = 8192
CUTOFF = 65536


def verify_life(r,prefix=''):
    t,end,reason,births = (r[prefix+k] for k in ('tick','end','reason','births'))
    check(0<t<=CUTOFF and 0<=births<=HORIZON,'life bounds')
    check((reason in (1,2) and t<=end<=CUTOFF) or (reason==end==0),'removal')
    check(end!=t or (reason==2 and births==0),'instant loss')
    return bool(end or t+HORIZON<=CUTOFF)


def anchor(data,i):
    check(len(data)==5 and data[:3]==ledger(i),f'historical counters or histograms {i}')
    r = dict(zip(FIELDS,map(int,data[3].split()),strict=True))
    terminal = list(map(int,data[2].split()[:7]))
    check(r['id']==i==terminal[0] and terminal[3]==CUTOFF,'assignment')
    r.update(terminal=terminal[5],all_births=terminal[6],parent_class=None,
             bit=None,post_size=None,other_switches=None,complete=None,
             sibling_complete=None)
    if not r['entrant']:
        check(all(r[k]==(-1 if k=='slot' else 0) for k in FIELDS[1:])
              and not data[4].strip(), 'absent entrant')
        return r
    a,b = r['parent_word'],r['mutant_word']
    level = exact.classify(a)
    check(level<2 and exact.classify(b)==2 and (a^b).bit_count()==1, 'entry genotype')
    check(not any(exact.universal(a,j) for j in range(4)) and
          any(exact.universal(b,j) for j in range(4)), 'switch behavior')
    check((exact.first_error(a) is None)==(level==1),'parent witness')
    check(0<r['parent']<r['entrant']<=256+r['all_births']
          and r['sign'] in (-1,1) and r['mode'] in (0,1), 'parent or start')
    r.update(parent_class=level,bit=(a^b).bit_length()-1,
             complete=int(verify_life(r)))
    if r['sibling']:
        check(r['parent']<r['sibling']<r['entrant'] and r['sibling_tick']<r['tick'],
              'prior sibling')
        r['sibling_complete'] = int(verify_life(r,'sibling_'))
    else:
        check(not any(r[k] for k in FIELDS if k.startswith('sibling_')), 'absent sibling')
    if r['slot']==-1:
        check(r['end']==r['tick'] and not data[4].strip(),'instant replacement')
        return r
    check(r['end']!=r['tick'] and 0<=r['slot']<256,'placement')
    raw = list(map(int,data[4].split()))
    check(len(raw)==256*6,'colony width')
    pop = [raw[j:j+6] for j in range(0,len(raw),6)]
    check(pop[r['slot']]==[b,r['sign'],r['mode'],0,64,0], 'anchor differs')
    live = [x for x in pop if x[4]>0]
    check(all(s in (-1,1) and m in (0,1) and z in range(4) and e<128 and gap in (0,1)
              for _,s,m,z,e,gap in live), 'invalid state')
    r.update(post_size=len(live),other_switches=sum(exact.classify(x[0])==2 for x in live)-1)
    return r


def score(raw,instant):
    n,death,removed,alive,family,turns = raw
    check(death+removed+alive==1 and min(raw)>=0, 'fate partition')
    check(alive<=family<=256 and (n or family==alive),'family census')
    check(n<=turns<=HORIZON and (turns==0)==instant and (not alive or turns==HORIZON),
          'turn accounting')
    if instant:
        check(tuple(raw)==(0,0,1,0,0,0),'instant outcome')
    return (n,int(n>0),death,removed,alive,family,turns)


def summarize(r,lines):
    """Produce at most four rows per pool. Each subset overlaps its balanced set."""
    if not r['entrant']:
        check(not lines,'counterfactual with no entrant')
        return []
    actual = int(r['sign']==1)+2*r['mode']
    check(len(lines)==TAPES*8, 'schedule count')
    groups = defaultdict(list)
    for line,key in zip(lines,product(range(TAPES),range(4),RATES),strict=True):
        i,k,s,q,*raw = line
        check(i==r['id'] and (k,s,q)==key, 'tape order')
        a,b = (score(v,r['slot']==-1) for v in (raw[:6],raw[6:]))
        groups[q,'balanced'].append((a,b))
        if s==actual:
            groups[q,'observed'].append((a,b))
    rows = []
    for (q,subset),pairs in groups.items():
        check(len(pairs)==TAPES*(4 if subset=='balanced' else 1),'start count')
        row = dict(id=r['id'],q=q,starts=subset,pairs=len(pairs))
        for arm,values in zip(('exact','copy'),zip(*pairs,strict=True),strict=True):
            for name,column in zip(METRICS,zip(*values,strict=True),strict=True):
                row[f'{arm}_{name}']=sum(column)
        row.update(wins=sum(a[0]>b[0] for a,b in pairs),
                   losses=sum(a[0]<b[0] for a,b in pairs),
                   ties=sum(a[0]==b[0] for a,b in pairs))
        rows.append(row)
    return rows


def collect(work,batches):
    assigned,observations = [],[]
    digests = {k:sha256() for k in ('capture','contest')}
    for ids in chunks(batches):
        raw = {}
        for step in digests:
            data = (work/f'{step}-{ids[0]}.txt').read_bytes()
            digests[step].update(data)
            raw[step] = data.splitlines(keepends=True)
        check(len(raw['capture'])==5*len(ids),'batch length')
        matched = defaultdict(list)
        for line in raw['contest']:
            values = list(map(int,line.split()))
            check(len(values)==16 and values[0] in ids, 'unknown continuation')
            matched[values[0]].append(values)
        for j,i in enumerate(ids):
            r = anchor(raw['capture'][5*j:5*j+5],i)
            assigned.append(r)
            observations.extend(summarize(r,matched[i]))
    assigned.sort(key=lambda r:r['id'])
    observations.sort(key=lambda r:(r['id'],r['q'],r['starts']))
    return assigned,observations,{k:v.hexdigest() for k,v in digests.items()}


def intervals(vectors,seed=128960303):
    """Resample pool positions, preserving every arm and setting as a block."""
    n = len(next(iter(vectors.values())))
    check(n and all(len(v)==n for v in vectors.values()),'unequal origins')
    rng = Random(seed)
    sums = {k:[] for k in vectors}
    for _ in range(REPEATS):
        indices = rng.choices(range(n),k=n)
        for k,values in vectors.items():
            sums[k].append(sum(map(values.__getitem__,indices)))
    result = {}
    for k,values in vectors.items():
        ordered = sorted(sums[k])
        result[k] = dict(n=n,estimate=round(sum(values)/n,7),
                         low=round(ordered[ceil(REPEATS*.025)-1]/n,7),
                         high=round(ordered[ceil(REPEATS*.975)-1]/n,7),
                         positive=sum(v>0 for v in values),zero=values.count(0),
                         negative=sum(v<0 for v in values))
    return result


def compare(rows,metrics=METRICS):
    """Separate means, then paired effects for both rates and their difference."""
    if not rows:
        return None
    samples,vectors,arms = {},{},{}
    for rate in RATES:
        group = [r for r in rows if r['q']==rate]
        samples[rate] = [r['id'] for r in group]
        totals = dict(pools=len(group),pairs=sum(r['pairs'] for r in group))
        for k in ('wins','losses','ties'):
            totals[k]=sum(r[k] for r in group)
        check(totals['pairs']==sum(totals[k] for k in ('wins','losses','ties')),
              'pair denominators')
        for metric in metrics:
            x,y = 'exact_'+metric,'copy_'+metric
            for arm in (x,y):
                totals[arm] = round(sum(r[arm]/r['pairs'] for r in group)/len(group),7)
            vectors[f'{rate}_{metric}'] = [(r[x]-r[y])/r['pairs'] for r in group]
        arms[str(rate)] = totals
    check(samples[1]==samples[8] and len(set(samples[1]))==len(samples[1]),'unmatched pools')
    for metric in metrics:
        vectors[f'1_minus_8_{metric}'] = [
            a-b for a,b in zip(vectors['1_'+metric],vectors['8_'+metric],strict=True)]
    return dict(means=arms,contrasts=intervals(vectors))


def historical(entries):
    siblings = [r for r in entries if r['sibling']]
    matched = [r for r in siblings if r['complete'] and r['sibling_complete']]
    strict = [r for r in matched if r['tick']+HORIZON<=CUTOFF]
    def group(part):
        if not part:
            return dict(n=0)
        diffs = [r['births']-r['sibling_births'] for r in part]
        return dict(n=len(part),entrant_births=sum(r['births'] for r in part),
                    sibling_births=sum(r['sibling_births'] for r in part),
                    **intervals(dict(difference=diffs)))
    return dict(missing=len(entries)-len(siblings),available=len(siblings),
                censored=len(siblings)-len(matched),complete=group(matched),
                full_scheduled_window=group(strict))


def summary(assigned,rows,digests):
    entrants = [r for r in assigned if r['entrant']]
    usable = [r for r in rows if r['starts']=='balanced']
    by_id = {r['id']:r for r in assigned}
    pool_gains = {r['id']:(r['exact_births']-r['copy_births'])/r['pairs']
                  for r in usable if r['q']==1}
    check(set(pool_gains)=={r['id'] for r in entrants}, 'incomplete sample')
    complete = [pool_gains.get(r['id'],0.) for r in assigned]
    not_run = sorted(set(range(ORIGIN,ORIGIN+1024))-set(by_id))
    return dict(digest=digests,assigned=len(assigned),not_run=not_run,
                matched_lines=3*len(assigned),entrants=len(entrants),
                extinct=sum(r['terminal']==0 for r in assigned),
                extinct_with_entry=sum(r['terminal']==0 for r in entrants),
                immediate_losses=sum(r['slot']==-1 for r in entrants),
                coexisting_switches=sum(bool(r['other_switches']) for r in entrants),
                parents_by_class=dict(sorted(Counter(r['parent_class'] for r in entrants).items())),
                by_bit=dict(sorted(Counter(r['bit'] for r in entrants).items())),
                tapes=TAPES,horizon=HORIZON,resamples=REPEATS,
                primary=compare(usable),
                availability=intervals(dict(births=complete)),
                observed_start=compare([r for r in rows if r['starts']=='observed'],
                                       metrics=('births','family')),
                parent_groups={str(cls):compare(
                    [r for r in usable if by_id[r['id']]['parent_class']==cls],
                    metrics=('births','family')) for cls in (0,1)},
                historical=historical(entrants))


def tsv(rows):
    out=StringIO()
    writer=DictWriter(out,fieldnames=tuple(rows[0]),quoting=QUOTE_ALL,delimiter='\t',lineterminator='\n')
    writer.writeheader()
    for r in rows:
        data=dict(r)
        for k in ('parent_word','mutant_word'):
            if k in data:
                data[k]=hex(data[k]) if data['entrant'] else ''
        writer.writerow(data)
    return out.getvalue().encode()


def report(work,batches,write):
    assigned,rows,digests = collect(work,batches)
    results = summary(assigned,rows,digests)
    results["independent_check_id"] = check_tape(work,batches)
    files = {'results.json':(json.dumps(results,indent=2)+'\n').encode(),
             'origins.tsv':tsv(assigned),'outcomes.tsv':tsv(rows)}
    for name,payload in files.items():
        path=HERE/name
        if write:
            path.write_bytes(payload)
        else:
            check(path.read_bytes()==payload, f'{name} differs')
        print(name,len(payload),sha256(payload).hexdigest())
