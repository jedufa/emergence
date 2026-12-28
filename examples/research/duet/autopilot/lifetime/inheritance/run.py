"""Recount real endpoint choices against every entry controller."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from ..ecology import run as e
from ..transmission import analysis as tx
from .native import SEED, SOURCE, HERE, check, n

DATA = HERE/'data'


@lru_cache(maxsize=1024)
def model(pair):
    left, right = (tx.decode(k) for k in pair)
    size = max(len(left), len(right))
    genes = [sum(x[k] for x in (left, right) if k < len(x)) for k in range(size)]
    return genes, e.late.p.OFFSETS[:e.late.p.OFFSETS.index(size)]


def divergence(pair, trace):
    genes, starts = model(pair)
    h = [0]*len(starts)
    for i, (action, energy, base) in enumerate(trace, 1):
        scores = list(base)
        for k, x in zip(starts, h, strict=True):
            for j in range(7):
                scores[j] += 96*e.sign(x)*genes[k+2+j]
        if scores.index(max(scores)) != action:
            return i
        h = e.next_hidden(genes, h, energy)
    return 0


def members(data):
    check(data['seed'] == SEED and data['gain'] == 96, 'wrong world or gain')
    entry = {uid: (a, b) for uid, a, b in data['entry']}
    all_pairs = dict(entry)
    for uid, (x, y) in enumerate(data['donors'], data['first_child']):
        all_pairs[uid] = (all_pairs[x//2][x%2], all_pairs[y//2][y%2])
    check(len(entry) == 512 and len(set(data['last'])) == 487, 'membership')
    return list(entry.values()), {uid: all_pairs[uid] for uid in sorted(data['last'])}


def table(rows):
    out = StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def summarize(rows):
    return dict(members=len(rows), choices=sum(r['age'] for r in rows),
                newborns=sum(not r['age'] for r in rows),
                at_least_16=sum(r['age'] >= 16 for r in rows),
                unmatched_at_16=sum(r['match16'] == 0 for r in rows),
                unmatched=sum(not r['matching'] for r in rows),
                silence_diverged=sum(r['silence'] > 0 for r in rows),
                needed_private=sum(not r['matching'] and r['silence'] > 0 for r in rows))


def generate(raw, results, sources, full=False):
    data = json.loads(SOURCE.read_bytes())
    entry, final = members(data)
    original = {tuple(sorted(pair)) for pair in entry}
    seen = {tx.signature(*pair, 96) for pair in original}
    rows, example = [], None
    chunks = [bytearray()]
    for (uid, pair), line, matches in zip(final.items(), raw.splitlines(), results.splitlines(), strict=True):
        if len(chunks[-1])+len(line) >= 500000:
            chunks.append(bytearray())
        chunks[-1].extend(line+b'\n')
        identity, age, *values = map(int, line.split())
        identity2, silent, *disagreements = map(int, matches.split())
        check(identity == identity2 == uid and 0 <= age <= 511 and len(values) == 9*age,
              'identity or exposure')
        check(len(disagreements) == 512 and all(0 <= v <= age for v in disagreements), 'prefix limits')
        trace = [(values[k], values[k+1], values[k+2:k+9]) for k in range(0, len(values), 9)]
        check(all(0 <= a < 7 and x > 0 for a, x, _ in trace), 'choice or energy')
        check(divergence(pair, trace) == 0 and divergence(('s', 's'), trace) == silent,
              'factual or silent replay')
        nonmatching = all(disagreements)
        existing = tuple(sorted(pair)) in original
        if existing:
            check(not nonmatching, 'entry genotype failed to match')
        for other, value in zip(entry, disagreements, strict=True):
            if tuple(sorted(other)) == tuple(sorted(pair)):
                check(value == 0, 'same controller disagreed')
        if full or (example is None and nonmatching):
            calculated = [divergence(other, trace) for other in entry]
            check(calculated == disagreements, 'independent scalar replay')
        if example is None and nonmatching:
            last = max(disagreements)
            example = dict(uid=uid, age=age, position=last, silent=silent,
                           final_candidates=disagreements.count(last),
                           before=[sum(v > i for v in disagreements) for i in range(last+1)],
                           choice=trace[last-1][0], energy_after=trace[last-1][1])
        rows.append(dict(uid=uid, age=age, present=int(existing),
                         signature_present=int(tx.signature(*pair, 96) in seen),
                         silence=silent, matching=disagreements.count(0),
                         match16=sum(not v or v > 16 for v in disagreements) if age >= 16 else '',
                         first_no_match=max(disagreements) if nonmatching else 0))
    check(sum(r['age'] for r in rows) > 0 and len(rows) == 487, 'endpoint coverage')
    check(b''.join(chunks) == raw, 'noncanonical inputs')
    check(set(sources) == set(n.d5.MODES) and len(set(sources.values())) == 2, 'build provenance')
    artifacts = {f'choices-{i+1}.txt': bytes(chunk) for i, chunk in enumerate(chunks)}
    artifacts.update({'matches.txt': results, 'individuals.csv': table(rows)})
    groups = {name: summarize([r for r in rows if r['present'] == flag])
              for name, flag in (('present', 1), ('absent', 0))}
    report = dict(protocol='duet.frozen.choices.v1', seed=SEED, entry=512, **groups,
                  overall=summarize(rows), first=example, native=sources,
                  transmission=e.digest(SOURCE.read_bytes()), choices=e.digest(raw),
                  hashes={k: e.digest(v) for k, v in artifacts.items()})
    artifacts['summary.json'] = (json.dumps(report, indent=2, sort_keys=True)+'\n').encode()
    return artifacts


def verify(folder=DATA, work=None, record=False, full=False):
    if work:
        def equal(name):
            main, alt = [(work/m/name).read_bytes() for m in n.d5.MODES]
            check(main == alt, 'different builds '+name)
            return main
        raw, results = equal('choices'), equal('matches')
        sources = {m: (work/m/'sources').read_text().strip() for m in n.d5.MODES}
    else:
        check(not record, 'raw native copies required')
        meta = json.loads((folder/'summary.json').read_bytes())
        sources = meta['native']
        raw = b''.join(p.read_bytes() for p in sorted(folder.glob('choices-*.txt'),
                                                       key=lambda p: int(p.stem.split('-')[1])))
        results = (folder/'matches.txt').read_bytes()
    artifacts = generate(raw, results, sources, full)
    if record:
        folder.mkdir(exist_ok=True, parents=True)
        for name, body in artifacts.items():
            n.a.save(folder/name, body)
    for name, body in artifacts.items():
        check((folder/name).read_bytes() == body, f'{name} drift')
    return json.loads(artifacts['summary.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=DATA)
    cli.add_argument('--work', type=Path)
    cli.add_argument('--full', action='store_true', help='also reconstruct all alternatives in Python')
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = verify(args.folder, args.work, args.record, args.full)
    print(result['overall'], result['first'])
