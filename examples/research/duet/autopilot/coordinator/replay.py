"""Reconstruct director decisions from the private archived surveys. Refuse native launches."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
import argparse, json, shutil, tempfile
from prospect.build import ROOT
from prospect.panel import fixed_file
from prospect.sim import require,encode
from .mission import spec,run,status,put,read

def replay(dest,audit=False):
    if not audit: dest.mkdir(exist_ok=True,parents=True)
    jobs=[('A','coverage',256,True),('B','memory',441,False),('B','timing',521,True),('C','memory',0,False)]
    for name,obj,cap,ref in jobs:
        s=read(ROOT/'samples'/name/'plan.json')
        settings=spec(s['first'],s['n'],'ABC'.index(name),obj,cap,ref)
        with tempfile.TemporaryDirectory() as work, patch('subprocess.Popen',side_effect=AssertionError('replay may not launch native work')):
            tmp=Path(work)
            # Adopt completed records only in a disposable copy. This exercises the live coordinator
            # retrospectively. The original, earlier plans and journal remain the scientific record.
            put(tmp/'mission.json',settings,False)
            for tag in ('samples','panels','masks','timing','release','retry'):
                p=ROOT/tag/name
                if p.is_dir(): shutil.copytree(p,tmp/tag/'run')
            with redirect_stdout(StringIO()):
                run(tmp,settings,until='survey')
                require(not status(tmp)['complete'],'premature completion')
                result=run(tmp,settings)
                require(status(tmp)['complete'],'incomplete')
                require(run(tmp,settings,audit=True)==result,'offline replay drift')
            record=dict(kind='retrospective director replay',cohort=name,plan=settings,
                        attention=read(tmp/'attention.json'),result=result)
            fixed_file(dest/(name+'-'+obj+'.json'),encode(record)+b'\n',audit)
            print(name,obj,result['extra_branches'],len(result['cases']),'cases, zero simulation calls',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    replay(ROOT/'decisions',a.audit)
