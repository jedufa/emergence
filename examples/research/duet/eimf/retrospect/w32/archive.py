"""Read-only pinned W32 archive adapter and temporary native actor builder."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = Path('examples/research/duet/autopilot/lifetime')
MANIFEST = 'd5ec11ba143073d070ca0c6f455e337d848bd847e9103b2bd4df572342626a0b'
CENSUS = {
    'level': '0521eccb77e9ad858a69abf1d31753b4ecbea421e001f7e21e416602445c0021',
    'order': '618ff3a955b7f182f7e1b958392f61da1fb99f41ef1a324b790261ab8778f8b0',
}
WIDTHS = [n*(n+9) for n in range(7)]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@dataclass
class Person:
    family: str
    seed: int
    uid: int
    age: int
    left: list
    right: list
    snapshot: list
    measured: list
    plan: object
    cues: tuple

    @property
    def n(self):
        return WIDTHS.index(max(len(self.left),len(self.right)))

    def payload(self):
        a,b = self.left,self.right
        m = self.snapshot
        z = [self.seed,self.uid,WIDTHS.index(len(a)),*a,WIDTHS.index(len(b)),*b,*m[4:],m[1]]
        for x,y in self.cues:
            z.extend((x,y))
        for t,k in enumerate(self.plan.cues):
            z.extend((k,self.plan.target(k,t,'informative')))
        for j,t in enumerate((28,48)):
            z.extend((self.plan.gaps[j],self.plan.changes[j]))
            z.extend(self.plan.target(k,t,'informative') for k in range(4))
        z.extend(self.measured)
        return (' '.join(map(str,z))+'\n').encode('ascii')


def panel(root):
    from examples.research.duet.autopilot.lifetime.reversal import protocol as q
    from examples.research.duet.autopilot.lifetime.reversal_review import observer
    from examples.research.duet.autopilot.lifetime.rosters import records
    data = root/BASE/'rosters/data'
    manifest = data/'summary.json'
    require(digest(manifest)==MANIFEST, 'archive manifest')
    hashes = json.loads(manifest.read_text())['sha256']
    seen = set()
    for family in CENSUS:
        path = root/BASE/'reversal/data'/f'{family}.jsonl'
        require(digest(path)==CENSUS[family], 'census digest')
        census = {r['seed']:r for r in map(json.loads,path.read_text().splitlines())}
        require(len(census)==256, 'assigned origins')
        files = sorted(x for x in hashes if x.startswith(family+'-') and x.endswith('.jsonl'))
        for name in files:
            path = data/name
            require(digest(path)==hashes[name], 'roster digest')
            for record in map(json.loads,path.read_text().splitlines()):
                seed = record['seed']
                require(seed not in seen, 'duplicate origin')
                seen.add(seed)
                row = census[seed]
                records.unpack(record,row)
                plan = q.schedule(seed,family)
                cues,gather,packets,flips,gaps = observer.schedule(family,seed)
                require(tuple(cues)==q.CUES[family] and tuple(v*4 for v in flips)==plan.changes
                        and (gaps[7],gaps[12])==plan.gaps, 'schedule agreement')
                for t,k in enumerate(plan.cues):
                    target = 5*int((cues[k] in gather)^(flips[0]<=t//4<flips[1]))
                    require(cues[k]==packets[t//4][t%4] and
                            plan.target(k,t,'informative')==target and
                            plan.target(k,t,'opposite')==5-target, 'schedule target')
                strands = record['strands']
                for m,r,v in zip(record['members'],row['roster'],
                                 record['result']['measures'],strict=True):
                    yield Person(family,seed,r[0],r[2],strands[m[2]],strands[m[3]],m,v,
                                 plan,tuple(cues))
    require(len(seen)==128, 'populated origins')


def build(work,engine):
    code = HERE/'probe.cpp'
    if engine=='dense':
        exe = work/'dense'
        subprocess.run(['g++','-std=c++20','-O3','-Wall','-Wextra','-Werror',
                        '-pedantic',str(code),'-o',str(exe)],check=True)
        return exe
    from examples.research.duet.autopilot.lifetime.rosters.capture import dev,census
    actor = census.HERE/'actor.cpp'
    opening = dev.stress.driver.old.opening

    def customize(cu,level,directory,alternate):
        require(cu.resolve().is_relative_to(work.resolve()),'temporary build only')
        dev.stress.customize(cu,level,directory,alternate)
        f = directory.parents[1]/'autopilot/lifetime/reversal/actor.cpp'
        require(f.resolve().is_relative_to(work.resolve()) and f.is_file() and
                f.resolve()!=actor.resolve(),'refuse source writes')
        f.write_text('#define WITH_DUET\n'+code.read_text())
        for name in ('projection.inc','partition.inc','future.inc'):
            shutil.copyfile(HERE/name,f.with_name(name))

    # Avoid copying large historical D2 ledgers into transient compiler inputs.
    # This binding is local to the build helper and is restored on return.
    minimal = SimpleNamespace(copytree=shutil.copytree,ignore_patterns=lambda *patterns:
                              shutil.ignore_patterns(*patterns,'*.jsonl','*.json','*.csv','*.gz'))
    with patch.object(opening,'shutil',minimal):
        return opening.build(work,'alt',actor,customize=customize)
