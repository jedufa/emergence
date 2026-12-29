"""Bound the three-fork threshold on every archived living entry."""
import argparse
from itertools import product
import json
from pathlib import Path
import tempfile

from ..needs import run as source
from ..reversal import bounds, native

HERE = Path(__file__).resolve().parent
STOCKS = ('32', 'abundant')
CUES = (-16, 0, 16)
PATTERNS = {'005', '055'}
ENTRY_SHA = 'd9e419449e257001c236e4d953307414756244e757eeb3be2de40529ed0e1b0f'
e, check = source.e, source.check


def forks(base, offset):
    """Scent is the sole difference between the three forks."""
    scores = [[a+b for a, b in zip(row, offset, strict=True)] for row in base]
    code = ''.join(str(native.winner(row)) for row in scores)
    return dict(code=code, middle=scores[1],
                ties=[row.count(max(row)) > 1 for row in scores])


def motor_bases(record, stock):
    row, person = record['first'][stock], record['person']
    original = row['features'].copy()
    original[1] = e.clip(person['energy']//8-16)
    bases = []
    for cue in CUES:
        f = original.copy()
        f[8] = cue
        bases.append(source.dot(person['policy'], f, [0]*7))
    return bases


def envelope(model, prefix, last):
    """Variable-row relaxation and a stricter fixed-prefix interval bound."""
    driven = []
    for sense, links in zip(model.sense, model.links, strict=True):
        parents = zip(links[:-1], driven, strict=True)
        driven.append(bool(sense or any(w and on for w, on in parents)))
    check(all(on or h == 0 for on, h in zip(driven, prefix, strict=True)), 'undriven row')
    free = tuple((-1023, 1023) if d else (0, 0) for d in driven)
    box = tuple((h, h) for h in prefix)
    for _ in range(10):
        box = bounds.advance(model, box, (1, 1023))
    fixed = bounds.advance(model, box, (last, last))
    check(inside(free, [lo for lo, _ in fixed]) and inside(free, [hi for _, hi in fixed]),
          'interval inclusion')
    return free, fixed


def inside(box, state):
    return all(lo <= h <= hi for (lo, hi), h in zip(box, state, strict=True))


def patterns(box, model, base):
    symbols = [range(native.sign(lo), native.sign(hi)+1) for lo, hi in box]
    result = {forks(base, model.score(s))['code'] for s in product(*symbols)}
    check(not {'05', '50'} <= {p[::2] for p in result}, 'anchor reversal')
    return result


def lookup(record, archive):
    cap, person = archive['capture'], record['person']
    model = native.Model(cap)
    _, width, prefix, readings, _, _ = native.p.decode(cap)
    xs = readings + person['bridge']
    check(person['uid'] == model.uid and len(xs) == 11 and xs[-1] == person['energy']
          and all(1 <= x <= 1023 for x in xs), 'entry history')
    # Replay only the private offsets through the native actor. The first
    # maximum of the offset by itself is irrelevant to the physical action.
    model.base = [0]*7
    model.lookup.clear()
    free, fixed = envelope(model, prefix, xs[-1])
    log = []

    def advance(inputs):
        a = native.Actor(model, False, log, tuple(prefix))
        for x in inputs:
            a.receive(x)
        check(inside(fixed, a.state), 'escaped enclosure')
        return a.scores()

    factual = advance(xs)
    check(log[0][2][6][1:1+width] == model.initial and
          log[0][2][-1][1:1+width] == tuple(person['hidden']) and
          list(factual) == source.memory(archive, person), 'factual private replay')
    pairs = []
    for lag in range(2, 12):
        v = xs[-lag]
        for kind, a, b in (('wide', 16, 128), ('local', max(1, v-1), v+1)):
            offsets = []
            for x in (a, b):
                changed = xs.copy()
                changed[-lag] = x
                offsets.append(advance(changed))
            pairs.append((kind, lag, a, b, offsets))

    rows, examples = [], []
    for stock in STOCKS:
        base = motor_bases(record, stock)
        measured = record['first'][stock]
        delivered = CUES.index(measured['features'][8])
        check([v+w for v, w in zip(base[delivered], factual, strict=True)] ==
              measured['scores'], 'factual stock score')
        response = forks(base, factual)['code']
        identity = dict(seed=record['seed'], uid=person['uid'], stock=stock)
        row = dict(**identity, width=width, factual=response)
        prior = patterns(free, model, base)
        current = patterns(fixed, model, base)
        check(response in current and current <= prior, 'nested contexts')
        for label, codes in (('free', prior), ('fixed', current)):
            row[label+'_middle'] = int({'0', '5'} <= {c[1] for c in codes})
            row[label+'_both'] = int(PATTERNS <= codes)
            row[label+'_codes'] = ' '.join(sorted(codes))
        for kind in ('wide', 'local'):
            row[kind+'_middle'] = 0
            row[kind+'_both'] = 0
        for kind, lag, a, b, offsets in pairs:
            left, right = (forks(base, o) for o in offsets)
            codes = {left['code'], right['code']}
            check(codes <= current, 'paired response outside enclosure')
            row[kind+'_middle'] += {'0', '5'} <= {c[1] for c in codes}
            if codes == PATTERNS:
                row[kind+'_both'] += 1
                examples.append(dict(**identity, kind=kind, lag=lag, low=a, high=b,
                                     left=left, right=right))
        rows.append(row)
    return rows, examples, native.encode(model, log)


def rates(rows):
    by_stock = {s: [r for r in rows if r['stock'] == s] for s in STOCKS}
    out = {}
    for test in ('free', 'fixed', 'wide', 'local'):
        for label in ('middle', 'both'):
            key = test+'_'+label
            sets = [{r['seed'] for r in group if r[key]} for group in by_stock.values()]
            out[key] = dict(zip(STOCKS, map(len, sets), strict=True),
                            union=len(set.union(*sets)), intersection=len(set.intersection(*sets)))
            if test in ('wide', 'local'):
                out[key]['pairs'] = {s: sum(r[key] for r in group) for s, group in by_stock.items()}
    return out


def evaluate():
    population = source.verify()['population']
    entries = (source.DATA/'entries.jsonl').read_bytes()
    check(e.digest(entries) == ENTRY_SHA, 'entry hash')
    subjects = [json.loads(row) for row in entries.splitlines()]
    rows, cases, inputs, outputs = [], [], [], []
    for rec, archive in zip(subjects, source.n.assignments()[1], strict=True):
        check(archive['seed'] == rec['seed'], 'origin order')
        if rec['person'] is None:
            continue
        data, examples, (x, y) = lookup(rec, archive)
        rows.extend(data)
        cases.extend(examples)
        inputs.append(x)
        outputs.append(y)
    check(len(rows) == 252 and len({r['seed'] for r in rows}) == 126, 'entry coverage')
    raw, expected = b''.join(inputs), b''.join(outputs)
    check(expected.count(b'\n') == 126*41*11, 'private updates')
    artifact = source.table(rows)
    info = dict(protocol='duet.threshold.entries.v1', origins=512, population=population,
                stocks=STOCKS, updates=expected.count(b'\n'), input_sha256=e.digest(raw),
                output_sha256=e.digest(expected), entries_sha256=ENTRY_SHA,
                table_sha256=e.digest(artifact), coverage=rates(rows), cases=cases)
    return info, artifact, raw, expected


def verify(folder=HERE, *, record=False, replay=False):
    info, table, x, y = evaluate()
    if replay or record:
        with tempfile.TemporaryDirectory() as work:
            native.verify(x, y, Path(work))
            for mode in native.BUILDS:
                name = 'actor-'+mode+'.sources'
                check((Path(work)/name).read_bytes() == (native.HERE/'data'/name).read_bytes(),
                      'native inputs drift')
    for name, body in [('contexts.csv', table), ('entries.json', (json.dumps(
            info, sort_keys=True, indent=2)+'\n').encode())]:
        if record:
            e.late.save(folder/name, body)
        check((folder/name).read_bytes() == body, 'entry result drift')
    return info


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=HERE)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--record', action='store_true')
    group.add_argument('--replay', action='store_true')
    opts = cli.parse_args()
    result = verify(opts.folder, replay=opts.replay, record=opts.record)
    print(result['protocol'], result['population'], result['coverage'])
