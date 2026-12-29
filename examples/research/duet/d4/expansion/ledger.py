"""Decode entry and final circuits without consulting population outcomes for admission."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from struct import unpack_from

from .. import audit, campaign, comparator, paired, run as r
from ..subjects_audit import decode, length, sign


def targets(b, n):
    """Bit j tags a directional difference in row j. Allow a nonadjacent source."""
    direct = set()
    result = 0
    for j in range(n):
        pos = length(j)
        sense = sign(b[pos])
        if not sense or b[pos+9+2*j]:
            continue
        parents = [k for k in range(j) if b[pos+9+2*k]]
        if not parents:
            direct.add(j)
        if (len(parents)==1 and parents[0] in direct
                and sign(b[pos+9+2*parents[0]])*sign(b[length(parents[0])]) == -sense
                and (b[pos+7]-b[pos+2])*sense > 0):
            result |= 1<<j
    r.require(bool(result & 2)==(comparator.circuit(b,n)==2), 'first two rows')
    return result


def census(directory, row, phase):
    frame = (directory/phase).read_bytes()
    prior = (directory/(phase+'.prior')).read_bytes()
    r.require(sha256(frame).hexdigest()==row[phase+'_sha256'] and
              sha256(prior).hexdigest()==row[phase+'_prior_sha256'], 'frame identity')
    roster = decode(frame)
    r.require(len(roster)==int(row['entry_active' if phase=='entry' else 'active']), 'living roster')
    masks, pos, width = [], 0, 0
    for j,(b,h,last) in roster.items():
        n = len(h)
        width += n>0
        uid,age = unpack_from('<Qi',prior,pos)
        r.require(uid==unpack_from('<Q',frame,32000+j*8)[0] and
                  age==unpack_from('<H',frame,26816+j*2)[0], 'UID or age')
        pos += 12
        if age:
            r.require(last==unpack_from('<i',prior,pos)[0], 'latest energy')
        previous = unpack_from('<i',prior,pos+4*(n+1))[0] if age>=2 else 0
        mask = targets(b,n)
        masks.append(mask)
        for k in range(n):
            if mask & (1<<k):
                change = sign(b[length(k)])*(last-min(1023,previous))
                r.require(h[k] == max(-1023,min(1023,change)), 'measured private state')
        pos += 4*(n+1)*min(age,7)
    r.require(pos==len(prior), 'trailing history')
    return dict(seed=row['seed'],arm=row['arm'],phase=phase,alive=len(roster),nonempty=width,
                narrow=sum(bool(m&2) for m in masks),wide=sum(bool(m) for m in masks),
                beyond=sum(bool(m&~2) for m in masks),multiple=sum(m.bit_count()>1 for m in masks),
                **{f'row{j}':sum(bool(m&(1<<j)) for m in masks) for j in range(1,6)})


def check(folder, block):
    # The historical commands omitted optional flags. A user replay may
    # explicitly select the CPU build or ask for Autopilot at the join.
    request = folder/'replay-request.json'
    req = r.assist.load(request) if request.exists() else dict(schema=campaign.SCHEMA, cohort=block)
    r.require(req.get('cohort')==block, 'wrong replay reservation')
    plan = campaign.plan(req)
    model = r.assist.load(folder/'model.json')
    receipt = r.assist.load(folder/'receipt.json')
    raw = folder/'results.csv'
    rows = audit.rows(raw)
    r.require(receipt['plan']==model['plan']==campaign.digest(plan)
              and receipt['model']==campaign.digest(model)
              and receipt['results_sha256']==r.digest(raw) and receipt['assigned']==len(rows)==256,
              'block identity')
    for key in ('ticks','decisions'):
        r.require(receipt[key]==sum(int(x[key]) for x in rows), 'block totals')
    r.require(receipt['survived']=={k:audit.bits([x for x in rows if x['arm']==k])
                                   for k in paired.ARMS}, 'block occupancy')
    endpoints = {k:{x['seed']: int(int(x['active']) > 0) for x in rows if x['arm']==k}
                 for k in paired.ARMS}
    left,right = reversed(paired.ARMS)
    contrast = r.assist.contrast(endpoints[left], endpoints[right], 1, False)
    r.require(receipt['contrasts']==[dict(left=left,right=right,**contrast)],
              'block paired contrast')
    review = paired.review(r.HERE/'expansion'/block/'assignments.csv',raw)
    r.require(review==json.loads((folder/'paired.json').read_text()), 'paired audit')
    if plan['autopilot']:
        r.require(receipt['review_sha256']==campaign.digest(review) and receipt['followup']==review['followup'],
                  'paired join')
    else:
        r.require('review_sha256' not in receipt and 'followup' not in receipt,'unexpected paired join')
    records = audit.rows(folder/'circuits.csv')
    r.require(len(records)==2*len(rows), 'census coverage')
    for i,(task,x) in enumerate(zip(plan['tasks'],rows,strict=True)):
        r.require(all(str(task[k])==x[k] for k in ('seed','field','arm')), 'allocation order')
        for q,(phase,endpoint) in enumerate((('entry','entry_active'),('normal','active'))):
            c = records[2*i+q]
            r.require((x['seed'],x['arm'],phase,x[endpoint])==(c['seed'],c['arm'],c['phase'],c['alive']),
                      'census identity')
            v = {k:int(val) for k,val in c.items() if k not in ('arm','phase','seed')}
            r.require(0<=v['narrow']==v['row1']<=v['wide']<=v['nonempty']<=v['alive']
                      and 0<=v['multiple']<=v['beyond']<=v['wide']<=v['narrow']+v['beyond']
                      and all(0<=v[f'row{j}']<=v['beyond'] for j in range(2,6))
                      and sum(v[f'row{j}'] for j in range(1,6))>=v['wide']+v['multiple'],
                      'impossible census')
    return records


def collect(work, folder, block):
    r.require(not folder.is_relative_to(r.REPO) and not work.is_relative_to(r.REPO), 'external only')
    p = campaign.load_plan(work)
    r.require(p['request'].get('cohort')==block,'wrong replay reservation')
    folder.mkdir(parents=True)
    if p['request'] != dict(schema=campaign.SCHEMA, cohort=block):
        r.emit(folder/'replay-request.json',p['request'])
    for k in ('results.csv','receipt.json'):
        shutil.copyfile(work/'join'/k, folder/k)
    shutil.copyfile(work/'model.json',folder/'model.json')
    records = []
    for i,x in enumerate(audit.rows(folder/'results.csv')):
        for phase in ('entry','normal'):
            records.append(census(work/'cases'/f'{i:06}'/'native',x,phase))
    r.table(folder/'circuits.csv',records)
    r.emit(folder/'paired.json',paired.review(r.HERE/'expansion'/block/'assignments.csv',
                                              folder/'results.csv'))
    verified = check(folder,block)
    print(block, 'reviewed',len(verified)//2,'worlds')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('block', choices=campaign.BLOCKS)
    cli.add_argument('work', type=Path)
    cli.add_argument('output', type=Path)
    a = cli.parse_args()
    collect(a.work.resolve(),a.output.resolve(),a.block)
