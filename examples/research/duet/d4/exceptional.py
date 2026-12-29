"""Explore one selected pressure survivor. Keep private genomes and tapes external."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from struct import unpack_from
import subprocess

from . import audit, pressure as p, run as r
from .expansion import alternating, ledger
from .subjects_audit import decode, length, sign

SEED = '1166693269'
FIELD = '1351603191'
PARENT = r.HERE/'data/pressure/b04'
RECEIPT = '68e31954fcf1c137e032a100117738d5a02a4fec8c8f19d515d30bb8e888a5a9'
ORIGINAL = '1f65bf53a4ae814f60d025c2c84b90802d9625545805af9571c5ed6f555e08f8'
ARMS = ('intact sham latest two three six silent entrants_latest descendants_latest '
        'silence_wide silence_masked silence_union only_masked only_union '
        'masked_latest union_latest other_latest omit_gain omit_loss').split()
PAIRS = [(r, s) for r in (8, 16) for s in (0, 16)]
POP = 'active narrow wide masked both'.split()
LINEAGE = POP + 'retained origins from_wide from_masked'.split()
RESULT = p.TOTALS + POP + ('balanced minimum low_tick newborns wide_decisions masked_decisions '
                           'both_decisions clipped eligible altered first before after').split()
FILES = ('development.csv', 'lineage.csv', 'copies.csv')


def original():
    r.require(r.digest(PARENT/'receipt.json') == RECEIPT, 'pressure receipt')
    proof = r.assist.load(PARENT/'receipt.json')
    group = r.HERE/'data/expansion/g1/worlds'
    index = r.assist.load(group/'index.json')
    r.require(index['tables']['results.csv']['b04']['sha256'] == proof['parent'], 'parent block')
    root, = (x for x in audit.rows(group/'results.csv')
             if x['seed'] == SEED and x['arm'] == 'rotating_scattered')
    r.require(root['field'] == FIELD, 'field')
    tables = []
    for k in ('settlement.csv', 'development.csv', 'challenges.csv'):
        r.require(r.digest(PARENT/k) == proof[k], 'pressure ledger')
        tables.append([x for x in audit.rows(PARENT/k) if x['seed'] == SEED])
    return root, tables, p.validate(root, tables)


def baseline(folder, exe=None):
    root, tables, _ = original()
    if exe:
        folder.mkdir(parents=True)
        with (folder/'errors').open('xb') as err:
            raw = subprocess.check_output([exe, folder, SEED, FIELD, p.schedule(FIELD)[2][:22]],
                                          timeout=1800, stderr=err)
        (folder/'raw').write_bytes(raw)
    observed = p.extract(folder, root, (folder/'raw').read_bytes())
    for source, replay in zip(tables, observed, strict=True):
        r.require(source == [{k: str(v) for k, v in x.items()} for x in replay], 'pressure replay')
    r.require(r.digest(folder/'raw') == ORIGINAL, 'original native tape')


def screens(b, h):
    """Rebuild the expressed graph independently by pruning silent source columns."""
    n = len(h)
    old = ledger.targets(b, n)
    pruned = b.copy()
    for i in range(n):
        p0 = length(i)
        if not pruned[p0] and not any(pruned[p0+9:p0+9+2*i:2]):
            r.require(h[i] == 0, 'unreachable row has state')
            for j in range(i+1, n):
                pruned[length(j)+9+2*i] = 0
    targets = ledger.targets(pruned, n)
    r.require(old & ~targets == 0, 'lost original target')
    return old, targets & ~old


def census(path, sources=None):
    """Decode both private strands. Include empty inherited strands in diversity."""
    frame = path.read_bytes()
    roster = decode(frame)
    labels = defaultdict(set)
    pairs = set()
    pos = 265472
    counts = dict.fromkeys(POP + ['alternating', 'new_pairs'], 0)
    possible = {k: [0, 0] for k in ('from_wide', 'from_masked')}
    for b, h, current in roster.values():
        old, extra = screens(b, h)
        for key, value in zip(POP, (1, old & 2, old, extra, old and extra), strict=True):
            counts[key] += bool(value)
        counts['alternating'] += alternating.matches(b, h)['any']
        alleles = []
        for _ in range(2):
            width, = unpack_from('<i', frame, pos)
            strand = frame[pos:pos+4+length(width)]
            pos += len(strand)
            alleles.append(strand)
            labels[strand].add((bool(old), bool(extra)))
            if sources is not None:
                r.require(strand in sources[0], 'unseen private strand')
                for i, limits in enumerate(possible.values()):
                    choices = {status[i] for status in sources[0][strand]}
                    limits[0] += all(choices)
                    limits[1] += any(choices)
        pair = tuple(sorted(alleles))
        pairs.add(pair)
        counts['new_pairs'] += sources is not None and pair not in sources[1]
        pos += 16+4*len(h)
        age, = unpack_from('<i', frame, pos)
        previous = unpack_from('<i', frame, pos+8)[0] if age >= 2 else 0
        difference = max(-1023, min(1023, current-min(previous, 1023)))
        for i, state in enumerate(h):
            if (old | extra) & (1 << i):
                r.require(state == sign(b[length(i)])*difference, 'signed difference')
        pos += 4+4*min(age, 6)+8*min(age, 2)
    r.require(pos == len(frame), 'strand coverage')
    counts.update(sequences=len(labels), pairs=len(pairs))
    for k, (low, high) in possible.items():
        counts[k+'_min'], counts[k+'_max'] = low, high
    return counts, (labels, pairs)


def parse(path):
    """Recompute all population counts at entry and each endpoint from private frames."""
    root = path/'frames'
    _, _, (start, dev, _) = original()
    r.require(r.digest(root/'prefix') == start['prefix'], 'prefix')
    for key, ref in [('settlement', start), ('entry', dev['permuted'])]:
        r.require((r.digest(root/key), r.digest(root/(key+'.prior'))) ==
                  (ref['sha256'], ref['prior']), 'development mismatch')
    inherited, sources = census(root/'entry')
    development, lineage, copies = [], [], []
    for line in (path/'tape').read_text().splitlines():
        label, a, b, *values = line.split()
        if label == 'development':
            development.append(dict(t=int(a), band=b, **dict(zip(POP, map(int, values), strict=True))))
            continue
        i, *data = map(int, values)
        row = dict(rate=int(a), shift=int(b))
        if label == 'lineage':
            lineage.append(dict(row, t=i, **dict(zip(LINEAGE, data, strict=True))))
            continue
        r.require(label == 'case' and 0 <= i < len(ARMS), 'copy code')
        row.update(arm=ARMS[i], **dict(zip(RESULT, data, strict=True)))
        file = root/f'{a}-{b}-{i}'
        final, _ = census(file, sources)
        r.require(all(row[k] == final[k] for k in POP), 'terminal structure')
        copies.append(dict(row, **final, sha256=r.digest(file), prior=r.digest(file.with_suffix('.prior'))))
    r.require(all(development[-1][k] == inherited[k] for k in POP), 'entry structure')
    return development, lineage, copies


def population(x):
    r.require(0 <= x['narrow'] <= x['wide'] <= x['active'] <= 512
              and 0 <= x['both'] <= min(x['wide'], x['masked'])
              and x['wide']+x['masked']-x['both'] <= x['active'], 'carrier population')


def check_case(x, control):
    population(x)
    t, n, alive = x['ticks'], x['decisions'], x['active']
    r.require(1 <= t <= p.END and t+511 <= n <= 512*t and 2*x['births'] <= n
              and alive <= x['births'] and (not alive or t == p.END)
              and 0 <= x['balanced'] <= 512 and bool(x['balanced']) == (t > p.BALANCED)
              and 0 <= x['minimum'] <= alive and 1 <= x['low_tick'] <= t
              and (alive or x['low_tick'] == t)
              and 0 <= x['risk'] <= n and 0 <= x['gathers'] <= n and 0 <= x['paid'] <= n
              and 0 <= x['earned'] <= 7*(n-x['risk']) and 0 <= x['lost'] <= 7*x['risk']
              and x['earned']+x['lost'] <= 7*x['gathers'] and 0 <= x['newborns'] <= n
              and 0 <= x['alternating'] <= alive and 0 <= x['sequences'] <= 2*alive
              and bool(x['sequences']) == bool(alive), 'physical ledger')
    r.require(0 <= x['new_pairs'] <= alive and 0 <= x['pairs'] <= alive
              and bool(x['pairs']) == bool(alive)
              and x['sequences'] <= 2*x['pairs'] and all(
                  0 <= x[k+'_min'] <= x[k+'_max'] <= 2*alive for k in ('from_wide', 'from_masked')),
              'inherited sequences')
    w, m, b = (x[k+'_decisions'] for k in ('wide', 'masked', 'both'))
    exposure = dict(intact=0, silence_wide=w, silence_masked=m, masked_latest=m,
                    silence_union=w+m-b, union_latest=w+m-b)
    r.require(0 <= b <= min(w, m) and 0 <= x['clipped'] <= w+m-b <= n
              and 0 <= x['altered'] <= x['eligible'] <= n
              and exposure.get(x['arm'], x['eligible']) == x['eligible']
              and all(re.fullmatch('[a-f0-9]{64}', x[k]) for k in ('sha256', 'prior'))
              and (x['prior'] == p.EMPTY) == (not alive), 'exposures or hashes')
    if x['arm'] in ('intact', 'sham'):
        r.require(not x['altered'] and x['first'] == -1, 'factual score drift')
    if x['first'] == -1:
        r.require(x['before'] == x['after'] == -1 and all(x[k] == control[k] for k in x
                  if k not in ('arm', 'eligible', 'altered')), 'unchanged actions')
    else:
        r.require(0 <= x['first'] < min(t, control['ticks']) and x['altered']
                  and 0 <= x['before'] < 7 and 0 <= x['after'] < 7
                  and x['before'] != x['after'], 'first divergence')


def validate(development, lineage, copies):
    _, _, (start, dev, trials) = original()
    clocks = [2400, 4800, 7200, p.SHARED]+[p.SHARED+i*p.CYCLE for i in range(1,25)]
    for t, band, x in zip(clocks, 'MMMM'+dev['permuted']['bands'], development, strict=True):
        population(x)
        r.require((x['t'], x['band']) == (t, band) and x['active'], 'development')
    for x, parent in [(development[3], start), (development[-1], dev['permuted'])]:
        r.require(all(x[k] == parent[k] for k in ('active', 'narrow', 'wide')), 'parent population')
    cases, history = iter(copies), iter(lineage)
    for rate, shift in PAIRS:
        for arm in ARMS:
            x = next(cases)
            r.require((x['rate'], x['shift'], x['arm']) == (rate, shift, arm), 'copy order')
            if arm == 'intact':
                control = x
            check_case(x, control)
            if shift == 0 and arm in ('intact', 'latest'):
                actual = trials['permuted', rate, arm]
                r.require(all(x[k] == actual[k] for k in actual.keys() & x.keys()), 'pressure outcome')
        n = control['ticks']
        marks = [*range(0, 513, 64), 1024, *range(2048, p.END, 2048)]
        for t in [q for q in marks if q < n]+[n]:
            y = next(history)
            population(y)
            r.require((y['rate'], y['shift'], y['t']) == (rate, shift, t)
                      and 0 <= y['retained'] <= y['active'] and (t < 512 or not y['retained'])
                      and 0 <= y['origins'] <= 2*y['active'] and bool(y['origins']) == bool(y['active'])
                      and min(y['from_wide'], y['from_masked']) >= 0
                      and y['from_wide']+y['from_masked'] <= 2*y['active'], 'inheritance')
            if not t:
                r.require(all(y[k] == development[-1][k] for k in POP)
                          and not y['both'] and y['retained'] == y['active'] == 512
                          and y['origins'] == 1024 and y['from_wide'] == 2*y['wide']
                          and y['from_masked'] == 2*y['masked'], 'entry inheritance')
            if t:
                r.require(y['origins'] <= prior['origins'], 'lost origin reappeared')
            if t == n:
                r.require(all(y[k] == control[k] for k in POP), 'terminal inheritance')
                r.require(control['sequences'] <= y['origins'] and
                          all(control[k+'_min'] <= y[k] <= control[k+'_max']
                              for k in ('from_wide', 'from_masked')), 'strand ancestry')
            else:
                r.require(y['active'], 'sample after extinction')
            prior = y
    r.require(next(cases, None) is None and next(history, None) is None, 'extra records')


def provenance():
    return dict(pressure_receipt=RECEIPT, pressure_output=ORIGINAL,
                design=r.digest(Path(__file__).with_suffix('.md')), driver=r.digest(Path(__file__)),
                native=r.digest(Path(__file__).with_suffix('.cpp')))


def verify(folder):
    info = r.assist.load(folder/'receipt.json')
    r.require(all(info[k] == v for k, v in provenance().items())
              and info['main']['tape'] == info['alt']['tape']
              and info['main']['binary'] != info['alt']['binary']
              and all(re.fullmatch('[a-f0-9]{64}', info[mode][k]) for mode in ('main', 'alt')
                      for k in ('binary', 'sources', 'tape')), 'receipt drift')
    tables = []
    for name in FILES:
        r.require(info[name] == r.digest(folder/name), 'table drift')
        tables.append([{k: v if k in ('band', 'arm', 'sha256', 'prior') else int(v)
                       for k, v in row.items()} for row in audit.rows(folder/name)])
    validate(*tables)
    return tuple(tables)


def assemble(work):
    baseline(work/'original')
    proof = provenance()
    result = []
    for mode in ('main', 'alt'):
        path = work/'replay'/mode
        copied = path/(mode+'-source')/r.HERE.relative_to(r.REPO)/'exceptional.cpp'
        r.require(proof['native'] == r.digest(copied), 'source changed')
        proof[mode] = dict(tape=r.digest(path/'tape'), binary=r.digest(path/mode),
                           sources=r.digest(path/(mode+'.sources')))
        result.append(parse(path))
    r.require(result[0] == result[1] and proof['main']['tape'] == proof['alt']['tape'],
              'independent builds disagree')
    validate(*result[0])
    folder = work/'aggregate'
    folder.mkdir()
    for name, rows in zip(FILES, result[0], strict=True):
        r.table(folder/name, rows)
        proof[name] = r.digest(folder/name)
    r.emit(folder/'receipt.json', proof)
    r.require(verify(folder) == result[0], 'published reconstruction')
    return folder


def run(work):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    work.mkdir(parents=True)
    baseline(work/'original', r.build(work/'pressure', 'main', 'pressure.cpp'))
    for mode in ('main', 'alt'):
        path = work/'replay'/mode
        frames = path/'frames'
        frames.mkdir(parents=True)
        exe = r.build(path, mode, 'exceptional.cpp')
        with (path/'errors').open('xb') as err, (path/'tape').open('xb') as tape:
            subprocess.run([exe, frames, p.schedule(FIELD)[2]], stdout=tape, stderr=err,
                           check=True, timeout=1800)
    return assemble(work)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('run', 'verify'))
    cli.add_argument('folder', type=Path)
    args = cli.parse_args()
    folder = args.folder.resolve()
    if args.operation == 'run':
        folder = run(folder)
    dev, history, copies = verify(folder)
    print(len(dev), 'development censuses,', len(history), 'lineage censuses,',
          len(copies), 'matched copies')
