"""Exploratory follow-up. Score from one reading only at specified decisions.

Run witness.py first, saving panels as WORK/witness-0 and WORK/witness-1.
This separate build changes the disposable harness, never the controller.
Trigger labels belong to the experimenter. No policy receives them.
"""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import time

from .build import HERE, REPO, customize, opening
from .witness import require, scores

POLICIES = ('intact', 'all', 'harm', 'movement', 'gain')
SELECT = r'''            const char* names[]={"intact","all","harm","movement","gain"};
            std::cout<<"copy "<<panel<<' '<<period<<' '<<j<<' '<<key<<' '<<names[rival]<<'\n';
            ReadingCounts c{};
            for (int step=0;z->live() && step<128;++step) {
                Test probe;
                const auto amount=step ? gate::amount[j] : 0;
                const auto a=step ? gate::action[j] : 0;
                const bool muted=rival==1 || (rival==2 && amount<0)
                    || (rival==3 && a>=1 && a<=4) || (rival==4 && amount>0);
                if (muted) probe.keep=1;
                const auto piece=play(*z,d4::Environment(origin),1,384,false,probe,obs);
                c.active=piece.active; c.ticks+=piece.ticks; c.decisions+=piece.decisions;
                c.gathers+=piece.gathers; c.earned+=piece.earned; c.lost+=piece.lost;
                c.altered+=piece.altered; c.births+=piece.births;
            }
'''


def build(work, mode):
    def stage(cu, level, directory, alternate):
        customize(cu, level, directory, alternate)
        root = directory.parents[4]
        manifest = (work.parent/'witness-0'/f'{mode}.sources').read_text()
        for line in manifest.splitlines():
            expected, path = line.split('  ')
            require(sha256((root/path).read_bytes()).hexdigest() == expected, 'source drift')
        src = root/(HERE/'witness.cpp').relative_to(REPO)
        text = opening.replace(src, src.read_text(), 'rival<count', 'rival<5')
        text = opening.replace(src, text, 'express(*z,j,rival);', 'express(*z,j,intact);')
        block = text[text.index('            Test probe;'):text.index('            assert(c.ticks')]
        prior = sha256(src.read_bytes()).hexdigest()
        src.write_text(opening.replace(src, text, block, SELECT))
        updated = opening.replace(src, manifest, prior, sha256(src.read_bytes()).hexdigest())
        (work/f'{mode}.sources').write_text(updated)

    return opening.build(work, mode, HERE/'witness.cpp', customize=stage)


def parse(raw, panel, period, policies):
    stream = iter(raw.decode('ascii').splitlines())
    tapes = {}
    for j in range(64):
        key = (0x6da70000 if panel else 0xd4ca1000)+257*j
        for p in policies:
            require(next(stream) == f'copy {panel} {period} {j} {key} {p}', 'assignment')
            lines = []
            for line in stream:
                lines.append(line)
                if line.startswith('end '):
                    break
            tapes[j, p] = lines
    require(next(stream, None) is None, 'duplicate rows')
    return tapes


def audit(raw, reference, panel, period):
    from .witness import POLICIES as original
    ref = parse(reference, panel, period, original)
    tapes = parse(raw, panel, period, POLICIES)
    for j in range(64):
        for p, control in (('intact', 'intact'), ('all', 'latest')):
            require(tapes[j, p] == ref[j, control], 'one-tick loop diverged')
        fees = {}
        for p in POLICIES:
            *body, end = tapes[j, p]
            e, state, prev, last_move = 30, (0, 0, 0), 0, False
            triggers = gathers = earned = lost = paid = altered = travel = 0
            first, alive, site = -1, 1, 256 if j == 34 else j
            for i, line in enumerate(body):
                row = list(map(int, line.split()))
                t, start, dest, stock, before, hp, charge = row[:7]
                act, intake, cost, after, health, live = row[17:]
                require(i == t and alive and start == site and e == before and
                        tuple(row[7:10]) == state and fees.setdefault(i, charge) == charge, 'state')
                muted = (p == 'all' or (p == 'harm' and prev < 0) or
                         (p == 'gain' and prev > 0) or (p == 'movement' and last_move))
                triggers += muted
                s = scores('latest' if muted else 'intact', stock, before, state)
                altered += s != scores('intact', stock, before, state)
                require(row[10:17] == s and act == s.index(max(s)), 'winner')
                if first < 0:
                    base = list(map(int, tapes[j, 'intact'][i].split()))
                    require(row[:2]+row[3:10] == base[:2]+base[3:10], 'unmatched copy')
                    if act != base[17]:
                        require(muted, 'unexpected first change')
                        first = i
                require(after == e-charge+intake-cost-(act == 5) and health <= hp and
                        live == int(min(after, health) > 0), 'ledger')
                paid += charge
                earned += max(0, intake)
                lost += max(0, -intake)
                gathers += act == 5
                travel += cost
                state = (after, after-state[0], after-state[0]-state[1])
                e, alive, site, prev, last_move = after, live, dest, intake, act in (1, 2)
            totals = [len(body), alive, gathers, earned, lost, paid, altered]
            require(list(map(int, end.split()[1:])) == totals and
                    (not alive or len(body) == 128), 'terminal counts')
            yield [panel, period, j, p, *totals, travel, e, e*alive, triggers, first]


def run(root):
    require(not root.is_relative_to(REPO), 'external directory required')
    work = root/'witness-selective'
    work.mkdir()
    for mode in ('main', 'alt'):
        exe = build(work, mode)
        start = time.monotonic()
        results = []
        for panel in (0, 1):
            for period in (0, 64):
                raw = subprocess.check_output([exe, str(panel), str(period)], timeout=240)
                name = f'tape{panel}-{period}.gz'
                if mode == 'main':
                    (work/name).write_bytes(gzip.compress(raw, mtime=0))
                else:
                    require(gzip.decompress((work/name).read_bytes()) == raw, 'build disagreement')
                ref = root/f'witness-{panel}'/f'tape{period}.gz'
                results.extend(audit(raw, gzip.decompress(ref.read_bytes()), panel, period))
                print(mode, panel, period, sha256(raw).hexdigest(), flush=True)
        print(mode, round(time.monotonic()-start, 3), 'seconds incl audit',
              sha256((work/f'{mode}.sources').read_bytes()).hexdigest(), flush=True)
    with (work/'rows.csv').open('x') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('panel period slot policy ticks alive gathers earned lost paid altered '
                         'travel energy living_energy triggers first_change').split())
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    run(parser.parse_args().work.resolve())
