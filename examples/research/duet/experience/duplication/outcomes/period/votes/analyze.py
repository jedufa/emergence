"""Verify partition controls and report survival for each selected population."""
from pathlib import Path
import argparse
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.outcomes.period.votes import study as s
read,check=s.read,s.check


def verify(folder,record):
    check((folder/'identity.txt').read_text()==s.identity(),'source')
    data=read(folder/'main.csv')
    check([(x['seed'],int(x['mask'])) for x in data]==[
        (r['seed'],k) for r in s.selected() for k in range(5,9)],'inventory')
    check(read(folder/'alt.csv')==[x for r in s.selected(True) for x in data if x['seed']==r['seed']],
          'alternate build')
    summary=[]
    for r in s.selected():
        block=[x for x in data if x['seed']==r['seed']]
        for x in block:
            def n(k):
                return int(x[k])
            check(0<=n('active')<=512 and 1<=n('ticks')<=14400 and (not n('active') or n('ticks')==14400),
                  'population or timing')
            check(n('ticks')<=n('decisions')<=n('ticks')*512 and
                  0<=n('births')<=n('decisions') and 0<=n('altered')<=n('decisions'),'counters')
            check(all(s.t.a.digest.fullmatch(x[k]) for k in ('sha256','inputs_sha256')),'checksums')
            if n('mask') in (7,8) or not n('altered'):
                key='lag3' if n('mask')==7 else 'normal'
                check(all(x[k]==r[key+'_'+k] for k in (*s.t.s.source.old.MEASURES,'sha256','inputs_sha256')),
                      'control drift')
        summary.append(dict(seed=r['seed'],intact=block[3]['active'],replace_isolated=block[0]['active'],
                            replace_other=block[1]['active'],replace_everything=block[2]['active']))
    check(record or (folder/'summary.csv').is_file(),'summary missing')
    s.t.a.table(folder,'summary.csv',summary)
    print('Verified 24 branches, 12 endpoint controls and 8 alternate repeats.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=s.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    verify(args.data,args.record)
