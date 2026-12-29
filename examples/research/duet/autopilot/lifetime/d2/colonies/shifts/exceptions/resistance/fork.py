"""One private state intervention in clonal colonies of two selected draws."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import tempfile
from .classify import selected
from .. import generate as g
from ..report import contrast
from ..ledger import check

HERE = Path(__file__).resolve().parent
FIELDS = ('pool exposed trial tick slot change shock correct_prior energy gap'.split()+
          [side+key for side in ('kept_','swapped_')
           for key in ('births','net','seen','alive','first','cue')])


def run(later=False):
    data = ''.join(' '.join(map(str,row))+'\n' for row in selected())
    with tempfile.TemporaryDirectory() as work:
        source = Path(work)/'fork.cpp'
        source.write_text(g.driver().split('void branch(')[0]+(HERE/'fork.cpp').read_text())
        exe = g.BASE.build(Path(work),False,source)
        lines = subprocess.check_output([exe]+(['later'] if later else []),input=data,text=True).splitlines()
    return [dict(zip(FIELDS,map(int,line.split()),strict=True)) for line in lines]


def compare(rows, field):
    d = [r['kept_'+field]-r['swapped_'+field] for r in rows]
    if not d:
        return None
    directions = contrast(d)
    directions.pop('passes')
    return dict(kept=sum(r['kept_'+field] for r in rows),
                swapped=sum(r['swapped_'+field] for r in rows),
                mean=mean(d), se=stdev(d)/len(d)**.5 if len(d)>1 else None, **directions)


def summary(rows,later=False):
    out = {}
    for pool in (9300204,9300249):
        for bad in (0,1):
            trials = [r for r in rows if r['pool']==pool and r['exposed']==bad]
            check([r['trial'] for r in trials]==list(range(256)), 'missing trial')
            found = [r for r in trials if r['slot']>=0]
            check(all(r['shock']<=bad and 0<r['energy']<=117 and
                      (513<=r['tick']<=640 if later else 1<=r['tick']<=512) and r['kept_cue']==r['swapped_cue']
                      for r in found),'impossible event')
            categories = {}
            for correct in (0,1):
                for change in (0,1):
                    for shock in (0,1):
                        subset = [r for r in found if
                                  (r['correct_prior'],r['change'],r['shock'])==
                                  (correct,change,shock)]
                        if subset:
                            categories[f'{correct}{change}{shock}'] = dict(
                                n=len(subset), births=compare(subset,'births'))
            out[f'{pool}-{bad}'] = dict(found=len(found), by_prior_change_exception=categories,
                    immediate_signed=compare([r for r in found if not r['gap']],'first'),
                    **{k:compare(trials,k) for k in ('births','net','seen','alive')})
    check(len(rows)==1024, 'trial count')
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--save')
    cli.add_argument('--later',action='store_true')
    opt = cli.parse_args()
    rows = run(opt.later)
    if opt.save:
        with open(opt.save,'w',newline='') as f:
            writer = csv.DictWriter(f,FIELDS,lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary(rows,opt.later),indent=2,sort_keys=True))
