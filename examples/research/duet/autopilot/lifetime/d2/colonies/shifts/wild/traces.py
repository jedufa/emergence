"""Second build and a separate block-by-block analysis of the first repeat in each pool."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
import sys
from . import analyze as a
from .generate import driver, edit, g
from ..theory import exact as e
from ..census import check


def source(rows):
    ids=','.join(str(r['example']) for r in rows)
    text=edit(driver(),'Observation o;',f'constexpr int ids[]={{{ids}}}; int watch=ids[id-{rows[0]["id"]}]; Observation o;')
    return edit(text,'x.energy+=net;',r'''if (x.rec.serial==watch) {
                    int truth=x.sign;
#ifdef EARLY
                    if (!cue && change) truth=-truth;
#endif
                    std::cout<<"t "<<id<<' '<<watch<<' '<<tick<<' '<<x.g<<' '
                             <<x.state<<' '<<x.energy<<' '<<cue<<' '<<truth<<' '
                             <<x.rule<<' '<<gather<<' '<<net<<'\n';
                }
                x.energy+=net;''')


def run(rows,folder,jobs):
    if not 1<=jobs<=8:
        raise ValueError('worker count')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'trace.cpp'
        path.write_text(source(rows))
        exe=g.base.build(Path(work),True,path)
        g.base.chunks(exe,rows[0]['id'],rows[-1]['id']+1,folder,jobs)


def parse(record,events):
    # Reconstruct the controller from its genotype and its own cue/rise stream.
    v=record['example_genome']
    act=e.rows_of(v)
    def pref(i):
        return 1 if act[i]==4 else -1
    def flip(i):
        return int(pref(i)!=pref(e.destination(v,i,0,False)))
    state,energy=0,64
    rows=[]
    blocks=[[]]
    for event in events:
        idx,actor,tick,code,i,opening,cue,payer,mode,take,net=event
        check((idx,actor,code)==(record['id'],record['example'],v),'identity')
        check(energy>0 and (state,energy)==(i,opening),'inconsistent private state')
        check(take==(cue==pref(i)) and net==-1+take*(7 if payer==cue else -9),'payment')
        change=False
        if rows:
            last=rows[-1]
            check(tick==last['tick']+1,'interrupted life')
            change=last['mode']!=mode
            if cue:
                check(not change and last['paying']==payer,'food changed during exposure')
            else:
                check(last['cue'] and payer==last['paying']*(-1 if mode else 1),'bad blank')
        else:
            check(cue!=0,'newborn pending gap')
        energy+=net
        divided=energy>=128
        if divided:
            energy-=64
        state=e.destination(v,i,cue,net>0)
        row=dict(tick=tick,state=i,energy_before=opening,cue=cue,paying=payer,
                 mode=mode,changed=change,preference=pref(i),belief=flip(i),
                 action='gather' if take else 'rest',delta=net,divided=divided,
                 energy=energy,correct=bool(take)==(cue==payer) if cue else None,
                 preference_after=pref(state),belief_after=flip(state))
        rows.append(row)
        if not cue:
            blocks.append([])
        blocks[-1].append(row)
    # Inspect complete signed blocks retrospectively. No observer stage flags used.
    repairs=[]
    for j in range(2,len(blocks)-1):
        gap,*offers=blocks[j]
        if not gap['changed'] or not offers or len(blocks[j+1])<2:
            continue
        if not all(any(r['action']=='gather' for r in b) for b in blocks[j-2:j]):
            continue
        prior=blocks[j-1][-1]
        if (gap['belief'],gap['preference'])!=(prior['mode'],prior['paying']):
            continue
        loss=next((r for r in offers if r['action']=='gather' and r['delta']<0),None)
        if not loss:
            continue
        check(not offers[0]['correct'] and loss['energy']>0 and
              loss['belief_after']==gap['mode'] and loss['preference_after']==gap['paying'],
              'failed correction')
        next_gap,offer=blocks[j+1][:2]
        # Independent intervention using historical rule and corrected preference.
        alternative=next_gap['preference']*(-1 if prior['mode'] else 1)
        other=int(alternative==offer['cue'])
        alt_pay=-1+other*(7 if offer['paying']==offer['cue'] else -9)
        effect=offer['delta']-alt_pay
        check((effect>0)==offer['correct']==(not next_gap['changed']),'effect sign')
        repairs.append(dict(change=gap['tick'],wrong=offers[0]['tick'],learned=loss['tick'],
                            mode=gap['mode'],return_tick=offer['tick'],benefit=effect,
                            old_action='gather' if other else 'rest',old_delta=alt_pay))
    first={}
    for event in repairs:
        if event['benefit']>0:
            first.setdefault(event['mode'],event['return_tick'])
    check(len(first)==2 and max(first.values())==record['example_tick'],'repeat not reproduced')
    return dict(pool=record['id'],serial=record['example'],genome=str(v),
                completed=record['example_tick'],episodes=repairs,steps=rows)


def check_all(rows,folder,ref):
    replay,logs=sha256(),sha256()
    events=defaultdict(list)
    for i in range(rows[0]['id'],rows[-1]['id']+1,8):
        name=f'{i}.txt'
        data=(folder/name).read_bytes().splitlines(keepends=True)
        same=b''.join(line for line in data if not line.startswith(b't '))
        check(same==(ref/name).read_bytes(),'second build mismatch')
        replay.update(same)
        for line in data:
            if line.startswith(b't '):
                logs.update(line)
                event=list(map(int,line.split()[1:]))
                events[event[0]].append(event)
    expected={r['id'] for r in rows if r['both']}
    check(expected==events.keys(),'wrong examples')
    cases=[parse(r,events[r['id']]) for r in rows if r['both']]
    return dict(replay_sha256=replay.hexdigest(),traces_sha256=logs.hexdigest(),
                cases=len(cases),steps=sum(len(c['steps']) for c in cases),
                episodes=sum(len(c['episodes']) for c in cases),
                successful=sum(e['benefit']>0 for c in cases for e in c['episodes']),
                first_by_pool_id=cases[0] if cases else None)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('primary',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--read',action='store_true')
    x=p.parse_args()
    rows,_=a.read(x.primary)
    if not x.read:
        with redirect_stdout(sys.stderr):
            run(rows,x.folder,x.jobs)
    print(json.dumps(check_all(rows,x.folder,x.primary),indent=2))
