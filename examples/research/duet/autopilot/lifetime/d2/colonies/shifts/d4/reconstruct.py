"""Rejoin the pinned public D4 CPU tables and reconstruct planned hazards."""
import csv
from hashlib import sha256
from itertools import product
import json

from engine.tw_rngv2.philox import philox4x32_10

SETTINGS = ('G0','G1','I0','I1')
RULES = ('intact','latest','two','silent','opposite')
COHORTS = tuple(f'b{i:02}' for i in range(9,17))
MOVING = 'rotating_scattered'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def planned(seed, field):
    """Independent form of D4 predictability.fields and portability.sample.

    Previous generation sites are irrelevant. Every controller is tested at
    four independently ranked addresses. No actual path enters these counts.
    """
    def rot(x,k):
        return ((x<<k)|(x>>(32-k))) & 0xffffffff

    def draw(domain, subject, retry=0):
        addr = (subject^rot(retry,17), rot(domain,7), domain^rot(retry,23), rot(subject,13))
        a,b,c,d = philox4x32_10(addr,(field,1))
        return a^b^c^d

    def order(n,domain):
        items = list(range(n))
        for j in range(n,1,-1):
            attempt = 0
            x = draw(domain,j-1)
            while x < (1<<32)%j:
                attempt += 1
                x = draw(domain,j-1,attempt)
            items[j-1],items[x%j] = items[x%j],items[j-1]
        return items

    def rank(site):
        return sha256(f'd4/portability/v1/site/{seed}/{site}'.encode()).digest()

    starts = sorted(range(1024),key=rank)[:4]
    ring = order(256,0xd4000004)
    index = {x:i for i,x in enumerate(ring)}
    bad = [int(draw(0xd4000001,p)%1024<384) for p in ring]

    def count_changes(bits, lag):
        return sum(x!=bits[(i+lag)%256] for i,x in enumerate(bits))

    # Each ring position belongs to four cells. Among 191 transitions,
    # grouped has 23 unit advances. Interleaved also wraps from 23 to 0.
    step = count_changes(bad,1)*4
    wrap = count_changes(bad,23)*4
    changes = {'G':23*step, 'I':8*23*step+7*wrap}
    result = {}
    for m in (0,1):
        addresses = order(1024,0xd4000040+m)
        ranks = [index[16*(a//64)+(a%32)//2] for a in map(addresses.__getitem__,starts)]
        first = [bad[p] for p in ranks]
        for clock in ('G','I'):
            streams = [[bad[(p+(i//8 if clock=='G' else i%24))%256] for i in range(192)]
                       for p in ranks]
            require([values[0] for values in streams]==first,'start exposure')
            result[clock+str(m)] = dict(
                hazards=4*sum(bad), equal_adjacent=191*1024-changes[clock],
                stationary_bad=sum(map(sum,streams)),
                stationary_changes=sum(a!=b for values in streams for a,b in zip(values,values[1:])))
        require(result['G'+str(m)]['stationary_bad']==result['I'+str(m)]['stationary_bad'],
                'unequal planned exposure')
    return result


def unique(rows, keys):
    out = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        require(key not in out, 'duplicate record')
        out[key] = r
    return out


def ledger(r):
    """Signed terms. Movement includes both action and terrain debit."""
    terms = [r['earned']-r['lost'], -r['gathers']-r['travel']-r['attacks'],
             -r['paid'], r['living']-r['energy']]
    require(r['living']==64*30+sum(terms),'raw energy ledger')
    return terms


def reduce_setting(raw, exposure):
    require(set(raw)==set(RULES),'missing rule')
    a = raw['intact']
    for rule,r in raw.items():
        require(r['trials']==64 and 0<=r['alive']<=64 and
                64+191*r['alive']<=r['ticks']<=64*192, 'duration')
        require(all(r[k]==exposure[k] for k in ('hazards','equal_adjacent')), 'map differs')
        require(0<=r['diverged']<=64 and r['diverged']<=r['altered']<=r['ticks']
                and a['alive']-r['alive']==r['alive_up']-r['alive_down'] and
                r['living_up']+r['living_down']<=r['diverged'] and
                (r['diverged'] or a['living']==r['living']), 'paired outcomes')
        ledger(r)
    out = dict(exposure, living=a['living'], alive=a['alive'], ticks=a['ticks'],
               risk=a['risk'], eligible=a['eligible'], switched=a['switched'])
    for k in RULES[1:]:
        r = raw[k]
        out[k+'_margin'] = a['living']-r['living']
        out[k+'_survival'] = a['alive']-r['alive']
        if k in ('latest','two'):
            out[k+'_scores'] = r['altered']
            out[k+'_actions'] = r['diverged']
        if k!='opposite':
            out[k+'_debit'] = a['paid']-r['paid']
    strong = raw['latest'] if raw['latest']['living']>raw['two']['living'] else raw['two']
    for name,i,j in zip(('intake','actions','charges','terminal'),ledger(a),ledger(strong),strict=True):
        out[name] = i-j
    return out


def source_rows(root):
    """Full rebuild from the D4 directory. Bind every input in the saved result."""
    digests = {}

    def read(rel):
        raw = (root/rel).read_bytes()
        digests[rel] = sha256(raw).hexdigest()
        if rel.endswith('.json'):
            return json.loads(raw)
        return list(csv.DictReader(raw.decode().splitlines()))

    def verified(dir_name,block,file_name,digest_key):
        folder = f'data/{dir_name}/{block}/'
        receipt = read(folder+'receipt.json')
        table = read(folder+file_name)
        require(receipt['block']==block and receipt[digest_key]==digests[folder+file_name],
                'D4 receipt mismatch')
        return receipt,table

    worlds, circuits = {},{}
    for g in (3,4):
        folder = f'data/expansion/g{g}/worlds/'
        for r in read(folder+'results.csv'):
            if r['arm']==MOVING:
                require(r['seed'] not in worlds,'duplicate world')
                worlds[r['seed']] = r
        for r in read(folder+'circuits.csv'):
            if r['arm']==MOVING and r['phase']=='entry':
                require(r['seed'] not in circuits,'duplicate circuit')
                circuits[r['seed']] = r
    require(len(worlds)==1024 and worlds.keys()==circuits.keys(),'entry census')

    rows, seen = [], set()
    for block in COHORTS:
        assigned = [a for a in read(f'expansion/{block}/assignments.csv') if a['arm']==MOVING]
        require(len(assigned)==128,'block size')
        trial_receipt, tests = verified('second_panel',block,'populations.csv','populations')
        birth_receipt, births = verified('parents',block,'communities.csv','rows')
        require(trial_receipt['parent']==birth_receipt['parent'],'different source populations')
        trial = unique(tests, ('seed','map','schedule','mode'))
        community = unique(births, ('seed','risk','mode'))
        members = {a['seed'] for a in assigned if int(worlds[a['seed']]['entry_active'])}
        require(len(members)==trial_receipt['entrants']==birth_receipt['entrants'],'entrant count')
        require(set(trial)==set(product(members,'01',('grouped','interleaved'),RULES)),
                'isolated assignments')
        require(set(community)==set(product(members,('384','288'),('intact','latest'))),
                'community assignments')
        for a in assigned:
            s = a['seed']
            require(s not in seen and worlds[s]['field']==a['field'],'world mismatch')
            seen.add(s)
            status = circuits[s]
            require(int(status['alive'])==int(worlds[s]['entry_active']), 'entry occupancy')
            if s not in members:
                continue
            motif = 'narrow' if int(status['narrow']) else ('wide' if int(status['wide']) else 'none')
            counts = {int(community[s,risk,k]['private']) for risk in ('384','288')
                      for k in ('intact','latest')}
            require(len(counts)==1 and 0<=min(counts)<=16, 'private donor count')
            meta = dict(seed=int(s), block=block, motif=motif, private=min(counts),
                        survived=int(int(worlds[s]['active'])>0))
            for risk in ('384','288'):
                left,right = [community[s,risk,k] for k in ('intact','latest')]
                require(left['block']==right['block']==block and left['sample']==right['sample']=='16',
                        'birth sample')
                meta['births'+risk] = int(left['children'])-int(right['children'])
            exposure = planned(s,int(a['field']))
            for key in SETTINGS:
                schedule = 'grouped' if key[0]=='G' else 'interleaved'
                group = {}
                for rule in RULES:
                    r = trial[s,key[1],schedule,rule]
                    require(r['cohort']==block,'incorrect cohort')
                    group[rule] = {k:int(v) for k,v in r.items() if k not in ('cohort','schedule','mode')}
                rows.append(dict(meta, setting=key, **reduce_setting(group,exposure[key])))
    require(len(seen)==1024 and len(rows)==161*4,'panel coverage')
    # Earlier selected comparison panel, kept separate throughout.
    receipt = read('data/predictability/receipt.json')
    rel = 'data/predictability/populations.csv'
    archive = read(rel)
    require(digests[rel]==receipt['table'],'earlier archive receipt')
    earlier = unique(archive,('seed','map','schedule','mode'))
    seeds = sorted({r['seed'] for r in archive})
    require(len(seeds)==20 and seen.isdisjoint(seeds) and
            set(earlier)==set(product(seeds,'01',('grouped','interleaved'),RULES)),
            'earlier cohort')
    previous = []
    for s in seeds:
        for key in SETTINGS:
            schedule = 'grouped' if key[0]=='G' else 'interleaved'
            group = {}
            for rule in RULES:
                r = earlier[s,key[1],schedule,rule]
                group[rule] = {k:int(v) for k,v in r.items() if k not in ('cohort','schedule','mode')}
            settings = {k:group['intact'][k] for k in ('hazards','equal_adjacent')}
            previous.append(dict(seed=int(s),setting=key,**reduce_setting(group,settings)))
    return rows,previous,digests
