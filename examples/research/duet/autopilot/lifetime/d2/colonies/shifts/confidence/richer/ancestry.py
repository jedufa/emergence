"""Reconstruct the pedigree at the richer fork without any new random draws.

Run as a module with a pool number and optional --repeat or --code. The
default follows the actual exposed endpoint rank, not a representative of
its genotype. Other codes select a specified occurrence in live slot order.

Ticks are completed steps since the fork. A child born on t may first act
on t+1. A resident at t satisfies born <= t < end. Event numbers start at
zero and distinguish separate mutations even when they produce identical
tables. The initial residents are the roots, not newborn founders.
"""
import argparse
from array import array
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from . import generate as g, report
from .. import assay as a

END = 262144
check = a.check

# Keep one parent edge per birth. Record a site only for an accepted bit
# flip. Clones reuse the same version, but keep their actual parent edge.
_SETUP = r"""
    const bool follow=noise==1;
    struct Birth { int parent, born, site; };
    std::vector<Birth> people;
    std::vector<int> stop;
    std::vector<std::string> roots;
    auto record=[&](int parent,int born,int site) {
        int index=int(people.size());
        people.push_back({parent,born,site});
        stop.push_back(262145);
        return index;
    };
    auto leave=[&](int person,int tick) {
        assert(stop.at(person)==262145);
        stop[person]=tick;
    };
"""

_DUMP = r"""
    if(follow) {
        assert(int(roots.size())==start);
        assert(int(people.size())==start+a.born);
        std::ofstream out("pedigree.txt");
        for(int i=0;i<int(people.size());++i) {
            const auto& b=people[i];
            out<<b.parent<<' '<<b.born<<' '<<stop[i]<<' '<<b.site;
            if(b.parent<0) out<<' '<<roots.at(i);
            out<<'\n';
        }
        for(const auto& x:pop) if(x.energy>0) {
            assert(stop.at(x.person)==262145);
            out<<"L "<<x.person<<' '<<x.g.text()<<'\n';
        }
        out.close();
        assert(out.good());
    }
"""


def instrument(repeat=False):
    """No changes to the warmup, counters, rank selection or random streams."""
    edit = g.g.old.source.n.g.edit
    before, body = g.driver(repeat).split('void branch(')
    before = edit(before, 'bool first=false;', 'bool first=false; int person=-1;')
    for old, new in [
        ('Colony pop;', 'Colony pop;'+_SETUP),
        ('#ifdef EARLY', '''if(follow && pop[j].energy>0) {
            pop[j].person=record(-1,0,-1);
            roots.push_back(pop[j].g.text());
        }
#ifdef EARLY'''),
        ('++a.died;', '++a.died; if(follow) leave(x.person,tick+1);'),
        ('++a.replaced;', '++a.replaced; if(follow) leave(pop[slot].person,tick+1);'),
        ('auto g=x.g;', 'auto g=x.g; int site=-1;'),
        ('a.edits+=g.flip(mut(168));', '''site=mut(168);
                    if(g.flip(site)) ++a.edits;
                    else site=-1;'''),
        ('kids.push_back({g,2*signs(2)-1,signs(2)});',
         '''kids.push_back({g,2*signs(2)-1,signs(2)});
                if(follow) kids.back().person=record(x.person,tick+1,site);'''),
        ('}\nint main(', _DUMP + '}\nint main('),
    ]:
        body = edit(body, old, new)
    return '#include <fstream>\n'+before+'void branch('+body


def flip(code, site):
    """Apply one successful site and expose its exact table address."""
    check(0 <= site < 168, 'invalid bit')
    i, bit = divmod(site, 3)
    was = int(code[i])
    now = was ^ (1 << bit)
    check(i >= 8 or now not in (2, 5), 'rejected edit')
    return code[:i] + str(now) + code[i+1:]


def describe(code, site):
    i, bit = divmod(site, 3)
    was, now = int(code[i]), int(flip(code, site)[i])
    if i < 8:
        return dict(bit=site, state=i, cue=bit-1, field='action',
                    before=(was >> bit) & 1, after=(now >> bit) & 1)
    state, offset = divmod(i-8, 6)
    return dict(bit=site, state=state, cue=offset//2-1,
                field='rise' if offset%2 else 'no_rise', before=was, after=now)


def _full(code):
    """Birth ladder bits. Reject impossible one- and two-gain prefixes first."""
    if int(code[0]) & 2:
        return 0
    flags = 0
    for bit, k in enumerate(a.SIGNS):
        if not int(code[0]) & (1 << k):
            continue
        x = int(code[9+2*k])
        y = int(code[9+6*x+2*k])
        if x == y or int(code[x]) & 5 != 1 << k or int(code[y]) & 5 != 1 << k:
            continue
        if a.gradient(a.archive.machine(code, True), k) == 31:
            flags |= 1 << bit
    return flags


def _read(file, ledger):
    # Negative parent marks an initial live slot. 'version' points to the
    # last successful edit, or to the original resident in its absence.
    parent, born, stop, version, site = (array('i') for _ in range(5))
    genomes, ranks, flags = {}, [], bytearray()
    for line in file:
        w = line.split()
        if w[0] == 'L':
            i = int(w[1])
            check(stop[i] == END+1 and genomes[version[i]] == w[2], 'living table')
            ranks.append(i)
            continue
        p, t, end, j = map(int, w[:4])
        i = len(parent)
        check((not i or t >= born[-1]) and 0 <= t <= end <= END+1, 'lifetime')
        check(p >= -1 and (i < ledger['start']) == (p == -1) == (t == 0), 'root')
        if p < 0:
            check(j == -1, 'initial mutation')
            genomes[i] = w[4]
        else:
            check(p < i and born[p] < t <= stop[p], 'parent lifetime')
            if j != -1:
                genomes[i] = flip(genomes[version[p]], j)
        v = i if i in genomes else version[p]
        version.append(v)
        flags.append(_full(genomes[i]) if v == i else flags[p])
        parent.append(p)
        born.append(t)
        stop.append(end)
        site.append(j)
    check(len(parent) == ledger['start']+ledger['born'], 'birth count')
    check(len(genomes) == ledger['start']+ledger['edits'], 'edit count')
    check(len(set(ranks)) == len(ranks) == stop.count(END+1) == ledger['live'], 'live count')
    check(Counter(genomes[version[i]] for i in ranks) == ledger['hist'], 'end census')
    check(sum(stop)-sum(born)-len(ranks) == ledger['choices'], 'exposure')
    check(ranks and genomes[version[ranks[ledger['rank']]]] == ledger['draw'], 'end draw')
    return parent, born, stop, version, site, genomes, flags, ranks


def _path(i, parent, born, stop, version, site, genomes, flags):
    path = []
    while i != -1:
        path.append(i)
        i = parent[i]
    path.reverse()
    changes = []
    for depth, i in enumerate(path):
        if i != version[i]:
            continue
        t = a.archive.machine(genomes[i], True)
        gradient = [a.gradient(t,k) for k in a.SIGNS]
        check(flags[i] == (gradient[0]==31)+2*(gradient[1]==31), 'birth ladder')
        later = [[u,k-1] for u in report.reachable(t) for k in a.SIGNS
                 if a.gradient(t,k,u) == 31]
        edit = describe(genomes[version[parent[i]]], site[i]) if depth else None
        changes.append(dict(id=i, tick=born[i], generation=depth, code=genomes[i],
                            edit=edit, gradient=gradient, later_full=later))
    # Every actual parent is retained. The change rows index this list by
    # generation and supply the table until the next successful edit.
    return [[i,born[i],stop[i]] for i in path], changes


def _rows(folder, pool):
    prefixes = (f'{pool} '.encode(), f'b {pool} '.encode())
    rows = b''.join(line for part in sorted(folder.glob('*.txt'))
                    for line in part.read_bytes().splitlines(keepends=True)
                    if line.startswith(prefixes))
    check(rows, 'missing original ledger')
    return rows


def background(versions, sign=1):
    """Test the latest acquisition on a focal path against earlier backgrounds.

    Pass replay()['versions'] in actual mutation order. Toggle the acquiring
    bit on every earlier version, including the initial resident. Each trial
    is separate. A toggle need not have the same direction on earlier tables.
    No mutant enters the original population. Padding before the first
    signed offer is a laboratory control, not a natural birth history.
    """
    check(sign in (-1, 1), 'sign')
    k = sign+1
    def full(code):
        return a.gradient(a.archive.machine(code, True), k) == 31

    status = [full(v['code']) for v in versions]
    transitions = [i for i in range(1, len(status)) if status[i] and not status[i-1]]
    if not transitions:
        return None
    index = transitions[-1]
    change = versions[index]
    bit = change['edit']['bit']
    capable, rejected, earlier = [], [], []
    for row in versions[:index]:
        if row['edit'] and row['edit']['bit'] == bit:
            earlier.append(dict(id=row['id'], tick=row['tick'], edit=row['edit']))
        try:
            alternative = flip(row['code'], bit)
        except ValueError:
            rejected.append(row['id'])
            continue
        if full(alternative):
            capable.append(row['id'])
    check(flip(versions[index-1]['code'], bit) == change['code'], 'ancestral edit')
    result = dict(sign=sign, acquisition=change['id'], tick=change['tick'], bit=bit,
                  earlier_site_changes=earlier, backgrounds=index, rejected=rejected,
                  full_after_toggle=capable)
    if index < 2:
        return result
    before, middle = versions[index-2:index]
    previous = middle['edit']['bit']
    check(flip(before['code'], previous) == middle['code'], 'preceding edit')
    if previous == bit:
        return result
    # The only nonhistorical combination is the final bit without the
    # preceding mutation. An illegal action change can make it unavailable.
    panel = []
    for bits, actual in (([], before), ([previous], middle), ([bit], None),
                         ([previous, bit], change)):
        code = before['code']
        for site in bits:
            try:
                code = flip(code, site)
            except ValueError:
                code = None
                break
        if actual:
            check(code == actual['code'], 'historical background')
        row = dict(bits=bits, historical_id=actual['id'] if actual else None, code=code)
        if code:
            t = a.archive.machine(code, True)
            row.update(unpadded=a.ladder(t, k, False), padded=a.ladder(t, k, True),
                       gradient=a.gradient(t, k))
        panel.append(row)
    return dict(result, panel=panel)


def replay(pool=12000009, repeat=False, *, code=None, occurrence=0, folder=None, series=None, birth_serial=None):
    """Verify every ledger byte, then follow one sampled individual or a specified birth."""
    ids = g.g.REPEAT if repeat else g.g.IDS
    check(pool in ids and occurrence >= 0, 'pool or occurrence')
    folder = Path(folder) if folder else (g.HERE/'repeat' if repeat else g.HERE)/'ledger'
    expected = _rows(folder, pool)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = work/'ancestry.cpp'
        src.write_text(instrument(repeat))
        exe = g.g.old.BASE.build(work, repeat, src)
        data = subprocess.check_output([exe, str(pool), str(pool+1)], cwd=work)
        check(data == expected, 'ledger byte mismatch')
        ledger = a.archive.branch(data.splitlines()[-1].decode('ascii'), END,
                                  signed_switches=True, gain=9)
        check(ledger['noise'] == 1 and ledger['cut'] == END and ledger['live'], 'no exposed draw')
        with (work/'pedigree.txt').open() as f:
            parent, born, stop, version, site, genomes, flags, ranks = _read(f, ledger)
    rank = ledger['rank']
    if code is not None:
        matches = [k for k,i in enumerate(ranks) if genomes[version[i]] == code]
        check(occurrence < len(matches), 'requested occupant absent')
        rank = matches[occurrence]
    else:
        check(occurrence == 0, 'occurrence requires code')
    if birth_serial is not None:
        check(code is None and 0 < birth_serial <= ledger['born'], 'invalid birth')
        endpoint = ledger['start']+birth_serial-1
        rank = ranks.index(endpoint) if endpoint in ranks else None
    else:
        endpoint = ranks[rank]
    path, changes = _path(endpoint, parent, born, stop, version, site, genomes, flags)
    counts = _counts(path, parent, born, stop, version, genomes, flags, series)
    return dict(pool=pool, repeat=repeat, tick=END, arm='exposed',
                ledger_sha256=sha256(data).hexdigest(), ledger_bytes=len(data),
                live=len(ranks), draw_rank=ledger['rank'], rank=rank, endpoint=endpoint,
                code=genomes[version[endpoint]], copies=ledger['hist'].get(genomes[version[endpoint]],0),
                generations=len(path)-1, edits=len(changes)-1, counts=counts,
                versions=changes, ancestry_id_born_end=path)


def _counts(path, parent, born, stop, version, genomes, flags, series):
    """Distinguish a clade, uninterrupted trait inheritance and exact identity."""
    last = path[-1][0]
    code = genomes[version[last]]
    delta = {}
    ladders = {}
    for mask, label in ((1,'negative'), (2,'positive')):
        acquires, losses = [], []
        for i, t, _ in path:
            prev = parent[i] >= 0 and bool(flags[parent[i]] & mask)
            if bool(flags[i] & mask) != prev:
                (acquires if not prev else losses).append(i)
        origin = acquires[-1] if flags[last] & mask else None
        ladders[label] = dict(acquired=acquires, lost=losses,
                              current=origin, tick=born[origin] if origin is not None else None)
        delta[label] = array('i',[0])*(END+2)
        if origin is not None:
            delta[label+'_clade'] = array('i',[0])*(END+2)
            delta[label+'_unbroken'] = array('i',[0])*(END+2)
    for name in ('live', 'exact'):
        delta[name] = array('i',[0])*(END+2)
    def span(name, i):
        d = delta[name]
        d[born[i]] += 1
        d[stop[i]] -= 1
    family, retained = bytearray(len(parent)), bytearray(len(parent))
    for i, p in enumerate(parent):
        span('live', i)
        if genomes[version[i]] == code:
            span('exact', i)
        if p >= 0:
            family[i] = family[p]
            retained[i] = retained[p] & flags[i]
        for mask, label in ((1,'negative'), (2,'positive')):
            if flags[i] & mask:
                span(label, i)
            if ladders[label]['current'] == i:
                family[i] |= mask
                retained[i] |= mask
            if family[i] & mask:
                span(label+'_clade', i)
            if retained[i] & mask:
                span(label+'_unbroken', i)
    totals = {}
    for name, d in delta.items():
        first = peak_tick = None
        n = peak = steps = 0
        for t in range(END+1):
            n += d[t]
            d[t] = n
            if n and first is None:
                first = t
            if n > peak:
                peak, peak_tick = n, t
            if t < END:
                steps += n
        check(n + d[-1] == 0, 'residence balance')
        totals[name] = dict(first=first, peak=peak, peak_tick=peak_tick,
                            peak_population=None, endpoint=n, cell_ticks=steps)
    for row in totals.values():
        if row['peak']:
            row['peak_population'] = delta['live'][row['peak_tick']]
    if series is not None:
        with Path(series).open('w',newline='') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow(['tick',*delta])
            w.writerows((t, *(v[t] for v in delta.values())) for t in range(END+1))
    return dict(ladders=ladders, occupancy=totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', type=int, nargs='?', default=12000009)
    parser.add_argument('--repeat', action='store_true')
    parser.add_argument('--code')
    parser.add_argument('--occurrence', type=int, default=0)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--series', type=Path)
    print(json.dumps(replay(**vars(parser.parse_args()))))
