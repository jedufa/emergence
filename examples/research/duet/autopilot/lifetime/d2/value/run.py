"""Direction of immediate action changes under paired private-state substitution."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from ..native import run as n

HERE = Path(__file__).resolve().parent
s,e,check = n.s,n.e,n.check
ARMS = ('switch','steady','scrambled')
MATCH = ('all','features','physical')
FIELDS = ('contexts','factual_hits','crossed_hits','changed','better','worse','neutral',
          'tied_change','both_binary','binary_changed','binary_energy','net_hits')


def match(left,right):
    if s.effective(left) != s.effective(right):
        return 0
    return 2 if all(left[k]==right[k] for k in ('before','site','health','fee','stock','features')) else 1


def effect(action, other, good, uptake, tied):
    target = 5 if good else 0
    delta = (action==target)-(other==target)
    binary = action in (0,5) and other in (0,5)
    change = action!=other
    return Counter(contexts=1,factual_hits=int(action==target),crossed_hits=int(other==target),
                   changed=int(change),better=int(delta>0),worse=int(delta<0),
                   neutral=int(change and delta==0),tied_change=int(tied and change),
                   both_binary=int(binary),binary_changed=int(binary and change),
                   binary_energy=(int(action==5)-int(other==5))*((2*good-1)*uptake-1) if binary else 0,
                   net_hits=delta)


def measure(left,right,person,weights,motors,depth):
    base,crossed,_ = s.readout(weights,motors,left,right)
    observed = s.SCENTS.index(s.effective(left)[8])
    actual,swap = base[observed],crossed[observed]
    a,b = s.winner(actual),s.winner(swap)
    check(a==left['action'] and (not depth or b==right['action']),'winner')
    good,u = left['good'],person['uptake']
    tied = any(x.count(max(x))>1 for x in (actual,swap))
    out = effect(a,b,good,u,tied)
    if a in (0,5) and b in (0,5):
        original = left['after']-left['before']
        def balance(x):
            return -left['fee']-int(x==5)+(2*good-1)*u*int(x==5)
        check(original==balance(a) and original-balance(b)==out['binary_energy'],'binary ledger')
    return out


def groups(t,first,second,stock):
    phase = int(t>=first)+int(t>=first+second)
    yield 'total'
    yield 'phase'+str(phase)
    yield 'stock_'+stock
    if phase and t-(first if phase==1 else first+second)<16:
        window = 'window'+str(phase)
        yield window
        yield window+'_'+stock


def recover(work):
    selected, traces, _ = n.historical(work)
    accumulated = defaultdict(Counter)
    rosters = defaultdict(list)
    digest = sha256()
    exposed = 0
    for archive,records in n.recordings(work,selected,traces):
        person = records['abundant']['person']
        if person is not None:
            exposed += 1
            weights,motors,_ = s.policy(archive,person)
        first,second,_,_ = e.schedule(archive['seed'])
        per = defaultdict(Counter)
        for level,record in records.items():
            branches = e.audit(record,archive)
            check(record['person']==person,'changed focal')
            if person is None:
                continue
            for arm in ARMS:
                for t,(left,right) in enumerate(zip(branches[1,arm],branches[-1,arm])):
                    check(left['good']!=right['good'] and left['cue']==right['cue'],'mapping')
                    depth = match(left,right)
                    pair = measure(left,right,person,weights,motors,depth)
                    pair.update(measure(right,left,person,weights,motors,depth))
                    for stratum in MATCH[:depth+1]:
                        for group in groups(t,first,second,level):
                            per[arm,stratum,group].update(pair)
        if person is not None:
            digest.update(json.dumps([(k,sorted(v.items())) for k,v in sorted(per.items())]).encode())
            for key,counts in per.items():
                accumulated[key].update(counts)
                rosters[key].append((counts['changed'],counts['net_hits'],counts['binary_energy']))
    check(exposed==126 and len(selected)==128,'eligibility')
    out = {}
    for key,counts in sorted(accumulated.items()):
        arm,stratum,group = key
        entries = rosters[key]
        for field in FIELDS:
            check(field in counts,'incomplete row')
        counts['individuals'] = len(entries)
        counts['people_changed'] = sum(a>0 for a,b,c in entries)
        counts['positive_people'] = sum(b>0 for a,b,c in entries)
        counts['negative_people'] = sum(b<0 for a,b,c in entries)
        counts['max_hits'] = max([0]+[b for a,b,c in entries])
        counts['min_hits'] = min([0]+[b for a,b,c in entries])
        out.setdefault(arm,{}).setdefault(stratum,{})[group] = dict(counts)
    return dict(sampled=len(selected),exposed=exposed,rows=out,group_sha256=digest.hexdigest())


def validate(doc):
    rows = doc['rows']
    check(doc['sampled']==128 and doc['exposed']==126 and len(bytes.fromhex(doc['group_sha256']))==32,
          'sample count')
    for arm in ARMS:
        for index,stratum in enumerate(MATCH):
            items = rows[arm][stratum]
            for group,row in items.items():
                check(row['contexts']%2==0 and row['net_hits']==row['better']-row['worse']
                      ==row['factual_hits']-row['crossed_hits'],'hit balance')
                check(row['better']+row['worse']+row['neutral']==row['changed']
                      and 0<=row['tied_change']<=row['changed']<=row['contexts'],'changes')
                check(row['positive_people']+row['negative_people']<=row['people_changed']
                      <=row['individuals']<=126,'cluster counts')
                if index:
                    check(row['contexts']<=rows[arm][MATCH[index-1]][group]['contexts'],'strata')
                    check(row['changed']%2==0,'matched change directions')
            for field in FIELDS:
                total = items['total'][field]
                check(total==sum(items[f'phase{i}'][field] for i in range(3)), 'phase sum')
                check(total==sum(items['stock_'+k][field] for k in n.n.STOCKS), 'stock sum')
                for i in (1,2):
                    check(items[f'window{i}'][field]==sum(items[f'window{i}_'+k][field]
                          for k in n.n.STOCKS),'window sum')
    observed = rows['switch']
    check([(observed[k]['total']['contexts'],observed[k]['total']['changed'])
           for k in MATCH]==[(58380,337),(26994,20),(26888,18)],'A0 mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    file = HERE/'results.json'
    result = recover(args.work) if args.work else json.loads(file.read_text())
    validate(result)
    if args.record:
        check(args.work is not None,'missing input')
        with file.open('x') as out:
            out.write(json.dumps(result,indent=2,sort_keys=True)+'\n')
    check(result==json.loads(file.read_text()),'result drift')
    for arm in ARMS:
        for match_level in MATCH:
            data=result['rows'][arm][match_level]
            print(arm,match_level,*[data['total'][k] for k in
                  ('changed','better','worse','neutral','binary_changed','binary_energy')],
                  [data[k]['net_hits'] for k in ('total','window1','window2')])
