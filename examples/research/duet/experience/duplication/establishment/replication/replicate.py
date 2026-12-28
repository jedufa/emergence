"""Repeat the fixed establishment comparison on the 192 outcome keys."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.establishment import run, audit

KEYS=list(map(int,(HERE.parents[1]/'outcomes/seeds.txt').read_text().splitlines()))
assert KEYS==[2815301581+8297*i for i in range(192)]
assert set(KEYS).isdisjoint(run.SEEDS)
CHECKS=KEYS[::16]+[KEYS[-1]]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,metavar='NEW_DIRECTORY',
                        help='Generate both CPU builds and tables in a new directory.')
    args=parser.parse_args()
    settings=dict(seeds=KEYS,checks=CHECKS)
    if args.replay is None:
        audit.audit(HERE/'data',**settings)
    else:
        folder=args.replay
        folder.mkdir()
        run.run(folder/'main','main',**settings)
        run.run(folder/'alt','alt',folder/'main',**settings)
        audit.audit(folder/'main',folder/'alt',True,**settings)


if __name__=='__main__':
    main()
