"""Check the frozen numerical evidence without starting simulations."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.withdrawal import replay as w

DATA=HERE/'data'
def load(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))

def verify():
    ref=w.reference()[w.CASES[0]]
    marks=load('frame.marks.csv')
    chain={r['node']: r for r in load('frame.ancestry.csv')}
    actions=load('frame.actions.csv')
    assert len(marks)==365 and len({r['agent'] for r in marks})==246
    assert len(actions)==512 and len(chain)==1220
    roots=Counter((r['writer'],r['site'],r['value']) for r in marks)
    assert roots=={('114612','31','-1'):308,('123314','22','1'):57}
    for r in marks:
        node=chain[r['leaf']]
        assert node['agent']==r['agent'] and node['side']==r['side']
        steps=0
        while node['parent']!='0':
            parent=chain[node['parent']]
            assert parent['root']==node['root'] and parent['value']==node['value']
            assert int(parent['tick'])<int(node['tick'])
            node=parent
            steps+=1
        assert node['agent']==r['writer'] and steps==int(r['hops'])
    split=load('splits.csv')
    assert [(r['treatment'],int(r['entries']),int(r['active'])) for r in split]==[
        ('third',365,0),('complement',1308,505),('sensor',57,512),('links',308,0)]
    with (HERE.parent/'withdrawal/rows.csv').open() as f:
        old=[r for r in csv.DictReader(f) if r['seed']==str(w.CASES[0][0]) and r['mode']=='1' and r['unit']=='2']
    for new, control in zip(split[:2],old):
        for k in ('entries','agents',*w.r.MEASURES,'sha256'):
            assert new[k]==control[k]
    fields=load('fields.csv')
    assert len(fields)==16
    assert Counter(r['treatment'] for r in fields if int(r['active']))=={'sensor':4,'complement':4}
    historic=load('prevention.csv')
    assert len(historic)==3
    for r in [historic[0],historic[2]]:
        assert {k:v for k,v in r.items() if k!='arm'}=={k:str(v) for k,v in ref.items()}
    assert historic[1]['normal_active']=='0' and historic[1]['normal_ticks']=='749'
    assert load('first_changes.csv')==[dict(decision_tick='43403',slot='21',agent='127625',factual='5',prevent='0')]
    factual={(r['field'],r['index']):r['values'] for r in load('witness-factual.csv')}
    prevent={(r['field'],r['index']):r['values'] for r in load('witness-prevent.csv')}
    assert factual['history','0']==prevent['history','0']=='18 12 20 14 22 16'
    assert factual['hidden','0']=='-18 12 12' and prevent['hidden','0']=='-18 12 0'
    for side in ('0','1'):
        a=list(map(int,factual['strand',side].split()))
        b=list(map(int,prevent['strand',side].split()))
        assert [i for i in range(len(a)) if a[i]!=b[i]]==[31] and a[31]==-1 and b[31]==0
        assert factual['lineage',side].split()[-1]=='114612:39025:1'
    assert (DATA/'witness-factual.csv').read_bytes()==(DATA/'witness-sham.csv').read_bytes()
    receipt={(r['study'],r['build'],r['relative_artifact']):(r['bytes'],r['sha256']) for r in load('receipts.csv')}
    for (study,build,path),value in receipt.items():
        if build=='main':
            assert receipt[study,'alt',path]==value,(study,path)
    assert receipt['witness','main','factual/frame.witness.native']==receipt['witness','main','prevent/frame.witness.native']
    assert receipt['witness','main','factual/frame.witness.native']==receipt['witness','main','sham/frame.witness.native']
    for k in ('factual','prevent','sham'):
        assert receipt['prevention','main',k+'/frame.actions']==receipt['witness','main',k+'/frame.actions']
    access=json.loads((DATA/'access.json').read_text())
    assert access['mutations']['proposals']==68164
    assert access['mutations']['forbidden_address']==18709
    assert access['mutations']['contrast_change']==21245
    print('Verified archived controls, full retained ancestry, all interventions, first changed action, cross-build receipts and local mutation census.')

if __name__=='__main__':
    verify()
