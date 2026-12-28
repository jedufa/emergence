"""Check the retained phase study or regenerate both CPU builds in a new directory."""
import argparse
from pathlib import Path

if __package__:
    from . import run, readout, signs
else:
    import run
    import readout
    import signs

STUDIES=[('phase',run,'receipts.csv'),('readout',readout,'readout_receipts.csv'),
         ('signs',signs,'sign_receipts.csv')]


def check():
    for _,study,_ in STUDIES:
        study.check()
    rows=[r for name in ('direction.csv','deletion.csv','readout.csv','signs.csv')
          for r in run.table(run.DATA/name)]
    historical=run.w.reference()[run.first.SEED,run.first.MODE]
    fixed=sum(int(historical[k]) for k in ('ticks','normal_ticks','third_ticks','remove_ticks'))
    ticks=2*(len(STUDIES)*fixed+sum(int(r['ticks']) for r in rows))
    print('Verified',len(rows),'challenge branches per build and',ticks,'CPU ticks including controls.')


def replay(root):
    root.mkdir()
    for name,study,receipts in STUDIES:
        main,alt=(root/(name+'-'+mode) for mode in ('main','alt'))
        study.simulate(main,'main')
        study.simulate(alt,'alt')
        run.require(study.compare(main,alt)==(run.DATA/receipts).read_bytes(),name+' replay drift')
    print('Reproduced both CPU builds, raw manifests and numerical tables.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',type=Path,help='new output directory for both CPU builds')
    a=p.parse_args()
    check()
    if a.replay: replay(a.replay)
