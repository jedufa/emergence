"""Audit the two cohorts, physical votes, frozen controls and both source transformations."""
from hashlib import sha256
from pathlib import Path
import tempfile
import sys
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.delay import energy, trace, votes

run=energy.r
a,build=run.a,run.build
opening=build.opening
data=HERE/'data'


def check_sources(receipt,alternate):
    lines=receipt.read_text().splitlines()
    items={Path(v[66:]):v[:64] for v in lines}
    a.check(len(items)==len(lines)==31,'source receipt length')
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for p in items:
            a.check(not p.is_absolute() and '..' not in p.parts,'source path')
            (root/p).parent.mkdir(parents=True,exist_ok=True)
            (root/p).write_bytes((opening.REPO/p).read_bytes())
        cu=root/'engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu'
        directory=root/opening.HERE.relative_to(opening.REPO)
        level=directory.parent/'level/study.hpp'
        opening.patch(cu,alternate)
        level.write_text(opening.replace(level,level.read_text(),'&& actions[p]==0);',
                         '&& gate::allowed(actions[p], w.header()[kNextAbsoluteTick]-1));'))
        build.customize(cu,level,directory,alternate)
        for p,digest in items.items():
            a.check(sha256((root/p).read_bytes()).hexdigest()==digest,'transformed input '+str(p))
    return set(items)


def verify():
    sources=[]
    controls=[]
    for mode in ('main','alt'):
        sources.append(check_sources(data/(mode+'.sources'),mode=='alt'))
        rows=a.read(data/('controls-'+mode+'.csv'))
        run.verify_controls(rows)
        for row in rows:
            a.audit_row(row)
        controls.append(rows)
    a.check(sources[0]==sources[1] and controls[0]==controls[1],'alternate control drift')
    a.verify(data)
    energy.verify(HERE/'energy',data)
    keys={v for _,seed,field,*_ in [*a.assignments(),*energy.assignments()] for v in (seed,field)}
    a.check(len(keys)==408,'assignment overlap')
    for balance in (False,True):
        trace.report(data,energy_only=balance)
    votes.verify(data)
    print('Both transformed builds, controls, assignments, summaries and vote reconstructions passed.')


if __name__=='__main__':
    verify()
