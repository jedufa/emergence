"""Reject any difference in a census, outcome accounting or final population."""
from argparse import ArgumentParser
from hashlib import sha256
import csv
import json
from pathlib import Path
from .generate import g, HERE
from ..confirmation.check import audit
from ..census import check, decode
from ..theory import exact

NAMES="""births acted divisions eligible lives missed harmful_first lethal acquired
no_contact crossed positive negative pos_take neg_take positive_gain negative_gain
after_hold after_flip once twice both same_tick born_after parents_after died
evicted alive""".split()
STAGES='before_offer before_update before_gap before_return'.split()
ENDS='dead displaced cutoff'.split()
COUNTS=NAMES+[stage+'_'+end for stage in STAGES for end in ENDS]
HEADER=['id',*COUNTS,'example','example_tick','example_genome']


def validate(r):
    check(min(r[k] for k in COUNTS if k!='negative_gain')>=0,'negative count')
    def balance(k,*others,stage=None):
        lost=sum(r[stage+'_'+end] for end in ENDS) if stage else 0
        check(r[k]==sum(r[j] for j in others)+lost,k+' accounting')
    balance('births','died','evicted','alive')
    balance('eligible','missed',stage='before_offer')
    balance('missed','acquired','no_contact',stage='before_update')
    balance('acquired','crossed',stage='before_gap')
    balance('crossed','positive','negative',stage='before_return')
    balance('positive','after_hold','after_flip')
    check(r['positive_gain']==9*r['positive']-2*r['pos_take'] and
          r['negative_gain']==-7*r['negative']-2*r['neg_take'],'effect direction')
    check(r['pos_take']<=r['positive'] and r['neg_take']<=r['negative'] and
          r['before_update_dead']>=r['lethal'] and r['harmful_first']<=r['missed'],
          'observation order')
    check(r['births']>=r['acted']>=r['lives']>=r['once']>=r['twice']>=r['both']
          >=r['parents_after']>=r['same_tick'] and r['eligible']>=r['lives'] and
          r['divisions']>=r['born_after']>=r['parents_after'] and
          r['positive']>=r['once']+r['twice'],'unit accounting')
    if r['both']:
        check(256<r['example'] and 0<r['example_tick']<65536 and
              exact.classify(r['example_genome'])==exact.TOGGLE,'example missing')
    else:
        check(r['example']==r['example_tick']==-1 and r['example_genome']==0,'spurious example')


def read(folder,start=g.START,stop=g.END):
    rows=[]
    digest=sha256()
    for i in range(start,stop,8):
        name=f'{i}.txt'
        raw=(folder/name).read_bytes()
        digest.update(raw)
        records=raw.splitlines(keepends=True)
        reference=(g.HERE/'ledger'/name).read_bytes().splitlines(keepends=True)
        wanted=[line for line in reference if line.split(None,3)[1:3]==[b'1',b'1']]
        check(len(records)==32 and [z for z in records if not z.startswith(b'c ')]==wanted,
              'changed history')
        for j in range(8):
            line=records[4*j+3]
            check(line.startswith(b'c '),'counter order')
            r=dict(zip(HEADER,map(int,line.split()[1:]),strict=True))
            last=decode(records[4*j+2].decode())
            check(last['cut']==65536 and last['id']==i+j==r['id'],'assignment')
            validate(r)
            n=sum(m for v,m in last['hist'].items() if audit(v)==exact.TOGGLE)
            check(n==r['alive'] and r['births']<=last['born'] and
                  r['divisions']<=last['born'] and r['example']<=256+last['born'],
                  'terminal cross-check')
            rows.append(dict(r,all_births=last['born'],terminal_size=last['live']))
    return rows,digest.hexdigest()


def summary(rows,digest):
    def group(part):
        events={k:sum(r[k] for r in part) for k in [*COUNTS,'all_births']}
        pools={k:sum(bool(r[k]) for r in part) for k in COUNTS}
        return dict(n=len(part),totals=events,pools=pools)
    return dict(replay_sha256=digest,matched_rows=3*len(rows),
                all=group(rows),no_survivors=group([r for r in rows if not r['terminal_size']]),
                terminal_without_exact=group([r for r in rows if r['terminal_size'] and not r['alive']]),
                terminal_with_exact=group([r for r in rows if r['alive']]))


def save(rows,path):
    with path.open('x') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def saved(path=HERE/'counts.csv'):
    with path.open() as stream:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(stream)]


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--save',type=Path)
    a=p.parse_args()
    rows,digest=read(a.folder)
    if a.save:
        save(rows,a.save)
    print(json.dumps(summary(rows,digest),indent=2))
