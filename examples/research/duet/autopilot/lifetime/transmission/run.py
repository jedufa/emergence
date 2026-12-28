"""Recount the D5 controller transmission receipts, optionally from both raw builds."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from . import analysis, native
from .native import a, check, d5

HERE = native.HERE
DATA = HERE/'data'


def digest(raw):
    return sha256(raw).hexdigest()


def encode(x):
    return (json.dumps(x, sort_keys=True, separators=(',', ':'))+'\n').encode()


def generate(folder, work=None):
    rows = d5.assignments()
    ancestry = json.loads((a.HERE/'results.json').read_bytes())
    original = (a.HERE/'worlds.csv').read_bytes()
    check(digest(original) == ancestry['tables']['worlds.csv'] and
          digest(d5.RESULT.read_bytes()) == ancestry['d5_sha256'], 'D5 anchor')
    last = {int(r['seed']): int(r['live']) for r in csv.DictReader(original.decode().splitlines())
            if r['cohort'] in ('last', 'endpoint')}
    summary, tables, example = [], {}, None
    if work:
        sources = {m: (work/m/'sources').read_text().strip() for m in d5.MODES}
        cohort_hash = sha256()
    else:
        saved = json.loads((folder/'results.json').read_bytes())
        sources = saved['sources']
    check(set(sources) == set(d5.MODES) and len(set(sources.values())) == 2 and
          all(len(x) == 64 for x in sources.values()), 'native builds')
    receipt_hashes = {}
    for row in rows:
        seed = int(row['seed'])
        n = last[seed] if int(row['active']) else 0
        filename = f'{seed}.json'
        if work:
            def read(name):
                left, right = [(work/m/f'{seed}.{name}').read_bytes() for m in d5.MODES]
                check(left == right, f'{seed} build disagreement {name}')
                return left

            raw = read('flow')
            cohort_hash.update(read('cohorts'))
            event = analysis.compress(raw, 257+int(row['births']), n)
            event.update(seed=seed, native_sha256=digest(raw))
        else:
            event = json.loads((folder/filename).read_bytes())
        check(event['seed'] == seed and len(event['native_sha256']) == 64, 'origin identity')
        entries, first = analysis.recount(event, row, n)
        summary.extend(entries)
        if example is None:
            example = first
        tables[filename] = encode(event)
        receipt_hashes[filename] = digest(tables[filename])
    if work:
        check(cohort_hash.hexdigest() == ancestry['transcripts']['cohorts'], 'historical census')
    tables['worlds.csv'] = a.encode(summary)
    receipt_hashes['worlds.csv'] = digest(tables['worlds.csv'])
    report = dict(protocol='duet.transmission.v1', worlds=len(rows), sources=sources,
                  panel_sha256=digest(d5.PANEL.read_bytes()), d5_sha256=digest(d5.RESULT.read_bytes()),
                  ancestry_sha256=digest((a.HERE/'results.json').read_bytes()),
                  births=sum(r['members'] for r in summary if r['cohort'] == 'births'),
                  hashes=receipt_hashes, first_response=example)
    tables['results.json'] = (json.dumps(report, sort_keys=True, indent=2)+'\n').encode()
    return tables


def verify(folder=DATA, work=None, record=False):
    check(not record or work is not None, 'native inputs required')
    tables = generate(folder, work)
    if record:
        folder.mkdir(parents=True, exist_ok=True)
        for name, body in tables.items():
            a.save(folder/name, body)
    for name, body in tables.items():
        check((folder/name).read_bytes() == body, f'{name} drift')
    return json.loads(tables['results.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=DATA)
    cli.add_argument('--work', type=Path, help='raw output of transmission.native')
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = verify(args.folder, args.work, args.record)
    print(result['worlds'], 'worlds,', result['births'], 'mutation-frozen births')
