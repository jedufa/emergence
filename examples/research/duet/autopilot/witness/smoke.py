"""Small integration test on one completed survey entrant, no discovery policy."""
import argparse
from pathlib import Path
import tempfile

from baseline.engine import require
from prospect import sim
from .worker import Witness, compile_exe, verify, OPS


def check(exe,survey,seed):
    data=sim.read_data(survey/'data'/f'{seed}.z')
    sim.verify(data['start'])
    require(data['start']['seed']==seed and data['start']['census']['living'],'choose a living entry')
    controls={v['mode']:v for v in data['branches']}
    with Witness(exe,seed) as w:
        require(w.start==data['start'],'development changed')
        traces={}
        for m in (0,8):
            r=traces[m]=w.measure(seed,m)
            require(r['branch']==controls[m],'control mismatch')
            print('control',m,sim.brief(r['branch'])['end'],'births',len(r['births']),flush=True)
        mode=next((m for m in (0,8) if traces[m]['births']),None)
        require(mode is not None,'choose an entry with an early birth')
        trace=traces[mode]
        event=next((v for v in trace['births'] if trace['frames'][v['tick']]['living']<512),
                   trace['births'][0])
        observed={}
        for op in OPS[1:]:
            r=observed[op]=w.measure(seed,mode,op,event)
            require(r['frames'][:event['tick']]==trace['frames'][:event['tick']],'changed prehistory')
            print(op,r['receipt'],flush=True)
        require(observed['sham']['branch']==trace['branch'] and
                observed['sham']['frames']==trace['frames'],'changed sham')
        for op in ('cancel','reserve'):
            frame=observed[op]['frames'][event['tick']]
            factual=trace['frames'][event['tick']]
            # With a full arena, the freed slot can go to a different
            # already planned pair in this same tick.
            change=factual['living']-frame['living']
            require((change==1 or (change==0 and factual['living']==512)) and
                    frame['births']+change==factual['births'] and frame['energy']==factual['energy'],
                    f'bad canceled birth {frame} vs {factual}')
        alternate=seed+1 if seed+1<2**32 else seed-1
        switch=w.measure(seed,mode,'reserve',event,suffix=alternate)
        require(switch['frames'][:event['tick']+1]==observed['reserve']['frames'][:event['tick']+1],
                'suffix changed prefix')
        require(w.measure(seed,mode,'reserve',event,suffix=alternate)==switch,'replay changed')
        bad=dict(switch,receipt=dict(switch['receipt'],hit=0))
        try: verify(bad,w.start,seed,mode,'reserve',event,alternate)
        except ValueError: pass
        else: raise ValueError('bad receipt accepted')
        require(w.measure(seed,mode)==trace,'trace changed after interventions')
    print('Witness controls, ancestry, prefix, interventions, suffix and replay passed.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--survey',type=Path,required=True)
    p.add_argument('--origin',type=int,required=True)
    p.add_argument('--exe',type=Path,help='existing worker, otherwise compile temporarily')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'worker' if not args.exe else args.exe.resolve()
        if not args.exe: compile_exe(exe)
        check(exe,args.survey,args.origin)


if __name__=='__main__': main()
