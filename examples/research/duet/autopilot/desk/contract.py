"""One casebook for AI and operator review. No execution or shell commands in a review."""
from pathlib import Path
import json,re
from datetime import datetime,timezone
from hashlib import sha256
from reliability import Journal

HERE=Path(__file__).parent
VERSION='emergence.review/1'
ACTIONS=('propose','narrow','park','instrument')
MAX_GROUPS=32
CAP=2_000_000

def demand(ok,reason):
    if not ok: raise ValueError(reason)
def digest(obj):
    b=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return sha256(b).hexdigest()
def decode(raw):
    def pairs(xs):
        obj={}
        for k,v in xs:
            demand(k not in obj,'duplicate key')
            obj[k]=v
        return obj
    return json.loads(raw,object_pairs_hook=pairs)

def load(path=HERE/'example.json'):
    data=decode(path.read_bytes())
    demand(data['revision']==digest(data['book']),'casebook digest mismatch')
    demand(data['book']['version']=='emergence.casebook/1','unknown casebook')
    ids=[c['id'] for c in data['book']['cases']]
    demand(len(ids)==len(set(ids)) and all(re.fullmatch('[a-z0-9-]+',s) for s in ids),'invalid case ID')
    return data

def lookup(snapshot,ident):
    for entry in snapshot['book']['cases']:
        if entry['id']==ident: return entry
    raise ValueError('unknown case')

def create(snapshot,ident,action,note,groups=0,previous=None):
    item=lookup(snapshot,ident)
    plan=item['proposal']
    return dict(schema=VERSION,revision=snapshot['revision'],case=ident,previous=previous,
                action=action,note=note,groups=groups,
                operation=plan['operation'] if action=='propose' else None)

def estimate(snapshot,review):
    demand(type(review) is dict and set(review)==set(
        'schema revision case previous action note groups operation'.split()),'unexpected review fields')
    ident=review['case']
    action=review['action']
    note=review['note']
    n=review['groups']
    prev=review['previous']
    demand(review['schema']==VERSION and review['revision']==snapshot['revision'],'stale casebook or schema')
    demand(prev is None or type(prev) is str and re.fullmatch('[a-f0-9]{64}',prev),'invalid prior decision ID')
    demand(action in ACTIONS,'unrecognized decision')
    demand(type(note) is str and 1<=len(note.strip()) and len(note)<=1200 and
           not any(ord(c)<32 and c not in '\t\n\r' for c in note),'invalid decision note')
    demand(type(n) is int,'integer group count required')
    item=lookup(snapshot,ident)
    plan=item['proposal']
    launching=action=='propose'
    if launching:
        demand(1<=n<=MAX_GROUPS and review['operation']==plan['operation'],'invalid proposal')
    else:
        demand(n==0 and review['operation'] is None,'unrequested work attached')
    count=n*len(plan['arms'])
    ticks=count*plan['upper_ticks_per_arm']
    demand(ticks<=CAP,'proposal exceeds preview ceiling')
    return dict(id=digest(review),case=ident,action=action,groups=n,branches=count,
            challenge_tick_ceiling=ticks,scope=plan['scope'] if launching else None,
            controls=plan['arms'] if launching else [],authority='review only',scheduled=False,
            exclusions='Preparation, prefix reconstruction, storage and retries require a separate reserve.')

def history(snapshot,folder,review=None):
    """Protect revisions per case. An exact repeated submission returns the original receipt."""
    if review is not None: receipt=estimate(snapshot,review)
    contract=dict(kind=VERSION,book_revision=snapshot['revision'])
    with Journal(folder,contract,0,readonly=review is None) as db:
        events=[]; last={}
        for key in db.keys():
            event=db.get(key)
            d=event['review']
            verify=estimate(snapshot,d)
            demand(key==verify['id'] and event['receipt']==verify and
                last.get(d['case'])==d['previous'],'broken decision trail')
            last[d['case']]=key
            events.append(event)
        if review is None: return dict(latest=last,events=events,pending=db.pending())
        key=receipt['id']
        if key in db.keys(): return db.get(key)
        demand(not set(db.pending())-{key},'another review is interrupted')
        prev=last.get(review['case'])
        demand(review['previous']==prev,'stale review. Read history and cite the current decision ID')
        return db.run(key,0,[prev] if prev else [],'Record a non-executable review decision',
            lambda:dict(review=review,receipt=receipt,recorded_utc=datetime.now(timezone.utc).isoformat()))

def brief(snapshot,limit=3):
    demand(type(limit) is int and 1<=limit<=25,'invalid page size')
    entries=snapshot['book']['cases']
    def one(case):
        p=case['proposal']
        return dict(id=case['id'],status=case['category'],question=case['title'],update=case['lead'],
                    against=case['counter'],next=p['question'],comparison_size=len(p['arms']),
                    scope=case['context'])
    return dict(revision=snapshot['revision'],open=len(entries),
                entries=[one(c) for c in entries[:limit]],remaining=[c['id'] for c in entries[limit:]],
                authority='Inference and proposals only. No queue or device is attached.')
