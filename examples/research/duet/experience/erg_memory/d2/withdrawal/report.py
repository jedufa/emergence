"""Check the evidence and recover two disjoint native assignment groups."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from .. import study as s

HERE = Path(__file__).resolve().parent
v, check, k = s.v, s.check, s.keys


def archive():
    records = v.read(HERE/'archived.json')
    check(sorted(records) == ['stock-'+i for i in ('16','32','64','abundant')], 'stocks')
    for key, e in records.items():
        ref = e.pop('sha256')
        data = json.dumps(e,sort_keys=True,separators=(',',':')).encode()
        check(sha256(data).hexdigest()==ref and e['audit_state']=='verified_complete', 'receipt')
        r = e['result']
        check(r['case_id']==key and r['ok'] and r['validity']=='VALID', 'wrong assay')
    return {name:x['result']['verdict'] for name,x in records.items()}


def load(exports):
    old,extra,prior = s.verify()
    data = v.verify(HERE)
    names = ('copy_all','copy_row3','fresh_all','fresh_row3')
    s.previous.joint({**old,**extra,**prior},data,order=names)
    check(set(data)==set(names), 'missing panel')
    if exports is not None:
        check(s.check_exports.check_all(exports,data)==4, 'exports')
    c,z = s.prefix(prior,1024)
    for name in names:
        plan,rec = data[name]
        mode = 'C' if name.startswith('copy') else 'F'
        arm = ('W' if name.endswith('_all') else 'R') + mode
        check(rec['source_revision']==v.PIPELINE and plan['founders']==1024 and
              tuple(v.check_plan(plan).values())==(k[mode],k[arm]) and
              plan['control_arm']==plan['arms'][0]['arm_id'] and
              plan['fields_per_founder']==1, 'design')
        c.add(plan,rec)
        z[k[arm]] = rec['performance']['logical_world_ticks'] - z[k[mode]]
    s.t.q.development(c,{},z)
    return (s.blocks.collect(old,792), (c,z), s.blocks.collect(old,2048)), data


def interval(hi, lo, m, arm):
    high,z = hi
    low,w = lo
    n = high.size-low.size
    a,b,r = k[m],k[arm+m],k['L'+m]
    entered = high.entry[a[0]]-low.entry[a[0]]
    both = high.intersection(a,b)-low.intersection(a,b)
    exposed = high.alive[b]-low.alive[b]
    ordinary = high.alive[a]-low.alive[a]
    gain,loss = exposed-both,ordinary-both
    neither = entered-both-gain-loss
    check(0<=entered<=n and min(neither,both,gain,loss)>=0, 'paired fates')
    delta = (z[b]-z[a])-(w[b]-w[a])
    read = (z[a]-z[r])-(w[a]-w[r])
    limits = s.t.q.duration.contrast(delta,entered,exposed,ordinary,(gain,loss),n)
    return dict(assigned=n, early=n-entered, entered=entered, neither=neither,
                both=both, ordinary_only=loss, removal_only=gain,
                removal_ticks=delta, reading_cost=read,
                double_death_bounds=limits['joint_failure_ticks_bounds'],
                beyond_survivors=delta>gain*14399)


def report(exports=None):
    cuts, data = load(exports)
    values = {}
    for mode in 'CF':
        for arm in 'WR':
            one,two,total = [interval(cuts[j],cuts[i],mode,arm)
                             for i,j in [(0,1),(1,2),(0,2)]]
            for field in ('assigned','entered','neither','both','ordinary_only',
                          'removal_only','removal_ticks','reading_cost'):
                check(total[field]==one[field]+two[field], 'inconsistent segments')
            values[arm+mode] = {'793-1024':one,'1025-2048':two,'combined':total}
    performance = {key:sum(r['performance'][key] for p,r in data.values()) for key in
                   ('physical_world_ticks','logical_world_ticks','failed_attempts',
                    'elapsed_seconds','active_batch_seconds')}
    return dict(cells=values,performance=performance,history=archive())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exports', type=Path)
    print(json.dumps(report(cli.parse_args().exports),indent=2,sort_keys=True))
