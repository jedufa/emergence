"""Positive control for the two living stock endpoints, CPU only."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile

from ..ecology import run as e, supply

HERE = Path(__file__).resolve().parent
RULES = ('energy', 'bin', 'harvest', 'fixed', 'ungated', 'scrambled')
STOCKS = ('abundant', '8')
check = e.check


def patch(stock):
    check(stock in STOCKS, 'unknown stock')
    apply = e.customize if stock == 'abundant' else supply.patch(8)

    def customize(cu, level, directory, alternate):
        apply(cu, level, directory, alternate)
        src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
        heading = 'void living_probe(Arena& z,const RosterSample& parent) {'
        code = src.read_text()
        check(code.count(heading) == 1, 'living entry drift')
        src.write_text(code.split(heading)[0] + '#include "../reference/relay.cpp"\n')
    return customize


def repeat(archives):
    receipts, sources = {}, {}
    for stock in STOCKS:
        for mode in ('main', 'alt'):
            with tempfile.TemporaryDirectory() as work:
                exe = e.opening.build(Path(work), mode, e.HERE/'probe.cpp', customize=patch(stock))
                # Includes the temporary probe and transitively included relay.
                sources[stock+'_'+mode] = e.source_hash(exe)
                records = []
                for archive in archives:
                    r = e.exercise(exe, archive)
                    for path in r['paths']:
                        # Reuse the wire format only. Never run ecology.audit on
                        # these designed branches or interpret them as natural.
                        path['arm'] = RULES[e.ARMS.index(path['arm'])]
                    records.append(r)
                    print(stock, mode, r['seed'], 'captured', flush=True)
                check(receipts.setdefault(stock, records) == records, 'native builds disagree')
    return receipts, sources


def update(rule, step):
    """Reconstruct the readout from a completed native event."""
    if not step['alive'] or rule == 'fixed':
        return False
    if rule == 'harvest':
        return step['intake'] < 0
    if rule != 'ungated' and step['action'] != 5:
        return False
    if rule == 'bin':
        return e.clip(step['after']//8-16) < e.clip(step['before']//8-16)
    check(rule in ('energy', 'ungated', 'scrambled'), 'unknown variant')
    return step['after'] < step['before']


def audit(receipt, archive, natural, stock):
    """Require the original physical entry and independent scalar playback."""
    seed = archive['seed']
    e.audit(natural, archive)
    for k in ('seed', 'uid', 'frame', 'prior', 'person'):
        check(receipt[k] == natural[k], 'historical entry drift')
    p = receipt['person']
    a, b, first, pairs = e.schedule(seed)
    arms = [(s, r) for s in (first, -first) for r in RULES]
    if p is None:
        check(not any(receipt[x] for x in ('paths', 'steps', 'fixtures')), 'entry substitution')
        return {key: [] for key in arms}
    e.fixtures(receipt['fixtures'], p)
    strands, width, _, _, _, gain = e.late.p.decode(archive['capture'])
    genes = [sum(s[i] for s in strands if i < len(s)) for i in range(e.late.p.OFFSETS[width])]
    for start in e.late.p.OFFSETS[:width]:
        genes[start+2:start+9] = [0]*7
    check([(path['sign'], path['arm']) for path in receipt['paths']] == arms, 'arms or polarity')
    raw = receipt['steps']
    check(len(raw) == len(set(map(tuple, raw))), 'duplicate native step')
    traces, used = {}, set()
    for path in receipt['paths']:
        polarity, rule = path['sign'], path['arm']
        steps = traces[polarity, rule] = []
        energy, health, hidden = p['energy'], p['health'], p['hidden']
        alive, direction = 1, 1
        for t, index in enumerate(path['route']):
            check(alive and t < len(pairs) and type(index) is int and 0 <= index < len(raw),
                  'invalid step reference or revival')
            used.add(index)
            d = e.unpack(raw[index], width)
            cue, other = pairs[t]
            good = (other if rule == 'scrambled' else cue) == (-polarity if a <= t < a+b else polarity)
            check((d['tick'], d['uid'], d['site'], d['age'], d['cue'], d['good']) ==
                  (e.ENTRY+t, p['uid'], p['site'], p['age']+t, cue, good), 'cue or identity')
            check((d['before'], d['health'], d['hidden']) == (energy, health, hidden), 'state drift')
            check(d['stock'] == 8 if stock == '8' else d['stock'] > 8, 'stock delivery')
            policy = [0]*112
            policy[88] = direction
            e.validate_step(d, dict(p, policy=policy), genes, gain)
            check(d['action'] == (5 if cue == direction else 0) and d['cue_flip'], 'designed action')
            steps.append(d)
            if update(rule, d):
                direction *= -1
            energy, health, hidden, alive = d['after'], d['remaining'], d['updated'], d['alive']
        check(not alive or len(steps) == len(pairs), 'truncated live branch')
    check(used == set(range(len(raw))), 'unreferenced data')
    for rule in RULES:
        e.common_prefix(traces[first, rule], traces[-first, rule])
    for s in (first, -first):
        e.common_prefix(traces[s, 'energy'], traces[s, 'scrambled'])
        check(traces[s, 'energy'] == traces[s, 'harvest'], 'energy and harvest disagree')
    return traces


def report(receipts, sources):
    check(set(receipts) == set(STOCKS), 'stock panel')
    check(set(sources) == {s+'_'+m for s in STOCKS for m in ('main', 'alt')}
          and len(set(sources.values())) == 4 and all(len(x) == 64 for x in sources.values()),
          'build identities')
    archives = e.assignments()
    originals = [json.loads(r) for r in (e.HERE/'data/receipts.jsonl').read_bytes().splitlines()]
    rows, artifacts, stats = [], {}, {}
    for stock in STOCKS:
        artifacts[stock+'.jsonl'] = b''.join(map(e.emit, receipts[stock]))
        for record, archive, original in zip(receipts[stock], archives, originals, strict=True):
            for (s, rule), steps in audit(record, archive, original, stock).items():
                row = e.measure(record['seed'], record['uid'], s, rule, steps)
                windows = [steps[t:t+16] for t in (row['first_switch'], row['second_switch'])]
                row.update(stock=stock, changes=sum(update(rule, d) for d in steps[:-1]),
                           both=int(all(len(w) == 16 and {d['action'] for d in w} == {0, 5}
                                        for w in windows)))
                rows.append(row)
        stats[stock] = {}
        for rule in RULES:
            group = [r for r in rows if r['stock'] == stock and r['arm'] == rule]
            totals = e.totals(group)
            for k in ('changes', 'both', 'horizon'):
                totals[k] = sum(r[k] for r in group)
            stats[stock][rule] = totals
    table = StringIO(newline='')
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    artifacts['branches.csv'] = table.getvalue().encode()
    summary = dict(protocol='duet.living.reference.v1', scope='designed CPU control only',
                   archived_sha256=e.ARCHIVE_HASH, builds=sources, origins=len(archives),
                   branches=len(rows), live_decisions=sum(r['ticks'] for r in rows),
                   artifacts={k: e.digest(v) for k, v in artifacts.items()}, results=stats)
    artifacts['summary.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    return artifacts


def verify(folder=HERE/'data', replay=False, record=False):
    if replay or record:
        receipts, sources = repeat(e.assignments())
    else:
        receipts = {s: [json.loads(r) for r in (folder/(s+'.jsonl')).read_bytes().splitlines()]
                    for s in STOCKS}
        sources = json.loads((folder/'summary.json').read_bytes())['builds']
    expected = report(receipts, sources)
    if record:
        folder.mkdir(exist_ok=True, parents=True)
        for name, body in expected.items():
            e.late.save(folder/name, body)
    for name, body in expected.items():
        check((folder/name).read_bytes() == body, f'{name} drift')
    return json.loads(expected['summary.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=HERE/'data')
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = verify(args.folder, args.replay, args.record)
    print(result['protocol'], result['branches'], 'copies,', result['live_decisions'], 'choices')
