"""One destination changed on a refused blank. Frozen comparisons in HOLD.md."""
import argparse
import json
from . import pauses as p
from .. import assay as a, report as r

HERE=p.b.q.g.HERE


def entries():
    actual=json.loads((HERE/'ancestry-12000095.json').read_text())['ancestry']['code']
    other=p.b.targets(True)[12100096][0][1]
    x=p.order.search(actual)
    y=p.order.search(other)
    a.check(x and y and all(x[k]==y[k] for k in x if k!='states'),'unmatched histories')
    return [(12000095,actual,x),(12100096,other,y)]


def variants(pool,code,witness):
    strong,weak=witness['states']
    cell=a.archive.machine(code,True)
    a.check(cell[strong][1][:2]==(0,0 if pool==12000095 else strong),'natural gap')
    a.check(cell[weak][1][:2]==(0,0),'weak gap')
    site=8+6*strong+2
    a.check(witness['sign']==-1 and strong>0,'anchor')
    modes={}
    for mode,dest in [('retain',strong),('reset',0)]:
        new=code[:site]+str(dest)+code[site+1:]
        tab=a.archive.machine(new,True)
        a.check(p.order.search(new)==witness,'original history')
        outcome=p.delay(tab,[strong,weak],witness['energy'],0)
        expect='pass' if mode=='retain' else 'merged'
        a.check(outcome==['pass']+[expect]*5,'retention')
        modes[mode]=tab
    a.check(cell==modes['reset' if pool==12000095 else 'retain'],'original version')
    return site,strong.bit_count(),modes


def trial(tables,lives):
    values=[]
    retained=reset=changed=0
    for life in lives:
        stay=a.play(tables['retain'],(life,),9)
        drop=a.play(tables['reset'],(life,),9)
        values.append(stay[0]-drop[0])
        retained+=stay[1]
        reset+=drop[1]
        no_pause=tuple(v for v in life if v[0]!=1)
        same=a.play(tables['retain'],(no_pause,),9)
        check=a.play(tables['reset'],(no_pause,),9)
        changed+=same!=check
    a.check(changed==0,'no-pause effect')
    return dict(retain_minus_reset=p.b.v.compare(values),
                retain_alive=retained,reset_alive=reset,no_pause_differences=changed)


def run():
    output={}
    for pool,code,witness in entries():
        site,bits,modes=variants(pool,code,witness)
        rec=dict(site=site,bit_changes=bits,code=code,witness=witness)
        for label,(h,e) in p.b.REGIMES.items():
            lives=a.tapes(49170512,4096,hazard=h,error=e)
            rec[label]=trial(modes,lives)
            print(pool,label,rec[label],flush=True)
        output[str(pool)]=rec
    return output


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    r.save(HERE/'hold.json',run(),cli.parse_args().write)
