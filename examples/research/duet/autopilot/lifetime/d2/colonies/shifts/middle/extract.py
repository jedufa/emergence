"""Export EIMF 1.1's unmodified schedules. No need for a live engine or an RNG."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
from ..census import check

HERE=Path(__file__).resolve().parent
SOURCES={'__init__':'346963ba7c52b070a748c9768f5d64692c470d3b3dfbd3d0460d18dd6048f743',
         'protocol':'b80878457deea31857da8134d56aa81d890a248f4afc5cb5891c2d906a5f60a2',
         'records':'3c3e79926d09cea8d045035c998982195341a5119bb3f96fd1fc5de1710ffbdb'}


def extract(parent,origin=10500000):
    for name,value in SOURCES.items():
        check(sha256((parent/'eimf'/(name+'.py')).read_bytes()).hexdigest()==value,
              'wrong EIMF revision')
    sys.path.insert(0,str(parent))
    from eimf import protocol as p
    check(Path(p.__file__).resolve()==(parent/'eimf/protocol.py').resolve(),'wrong import')
    for task in (1,2):
        for repeat in range(64):
            tape=p.schedule(f'T{task}',origin,repeat)
            for positive in (0,1):
                for offer,decoy in zip(tape.offers(bool(positive),'informative'),
                                       tape.offers(bool(positive),'unrelated'),strict=True):
                    check((offer.tick,offer.cue,offer.target)==(decoy.tick,decoy.cue,decoy.target),
                          'different assignments')
                    yield (task,repeat,positive,offer.tick-tape.entry,
                           sum(offer.tick>=t for t in tape.changes),offer.cue//16,
                           offer.target//5,int(offer.good),int(decoy.good))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path,help='verified parent of the eimf package')
    for row in extract(p.parse_args().parent):
        print(*row)
