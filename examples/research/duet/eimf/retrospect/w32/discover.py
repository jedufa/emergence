"""Rebuild W32's full historical screen, then derive and test choice recurrences."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ...records import digest, encode, require
from . import archive, reduction, scalar

# Frozen exploratory reference receipts. Discover cases by running the complete
# census, never by starting with the 824 positives or a list of model labels.
PANEL = 'e9e1255be6c5261576b9acd68cac0d7a13e24d4debded7b25a5f30e9d58a6e94'
GAPS = '94cd55cb732395ec0183585fbf0594c44dcc8d9f1a912919416ca7ef75ce0b90'
MACHINES = 'abdafd9039ff86c251027132fbbd833d8024dd29409b9da3989f3878cacd10c7'


def compile_helper(work, name):
    exe = work / name
    subprocess.run(['g++', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror', '-pedantic',
                    archive.HERE / (name + '.cpp'), '-o', exe], check=True)
    return exe


def prepare(work):
    people = {}
    with (work / 'panel').open('wb') as out:
        for p in archive.panel(archive.ROOT):
            key = p.seed, p.uid
            require(key not in people, 'duplicate historical identity')
            out.write(p.payload())
            people[key] = p
    require(len(people) == 34215 and archive.digest(work / 'panel') == PANEL, 'panel identity')
    return people


def screen(work, engine):
    exe = archive.build(work, engine)
    with (work / 'panel').open('rb') as src, (work / 'gaps').open('wb') as out:
        subprocess.run([exe, '4096'], stdin=src, stdout=out, stderr=subprocess.PIPE, check=True)


def select(work, people):
    require(archive.digest(work / 'gaps') == GAPS, 'gap ledger differs from historical replay')
    selected, counts = {}, Counter()
    with (work / 'gaps').open(encoding='ascii', newline='') as fp:
        reader = csv.DictReader(fp)
        for key in people:
            paths = []
            for gap in (1, 2):
                r = next(reader, None)
                require(r and (int(r['seed']), int(r['uid'])) == key and int(r['gap']) == gap,
                        'incomplete or misordered gap pair')
                status, path = r['status'], r['path']
                if status == 'open':
                    status, path = r['closure'] or r['refined'], r['witness']
                require(status in ('found', 'constant', 'equal', 'cue_fixed', 'closed',
                                   'inductive', 'same_projection'), 'unresolved historical gap')
                require(bool(path) == (status == 'found'), 'gap witness missing')
                counts[status] += 1
                paths.append(path)
            if any(paths):
                selected[key] = paths
        require(next(reader, None) is None, 'extra gap rows')
    require(len(selected) == 824 and counts['found'] == 1443, 'screen coverage')
    return selected, counts


def classify(work, people, selected):
    inputs = b''.join(people[key].payload() for key in selected)
    raw = subprocess.check_output([compile_helper(work, 'machines')], input=inputs)
    require(sha256(raw).hexdigest() == MACHINES, 'historical scalar proof mismatch')
    rows = {}
    for key, r in zip(selected, csv.DictReader(StringIO(raw.decode('ascii'))), strict=True):
        require((int(r['seed']), int(r['uid'])) == key, 'formula origin mismatch')
        rows[key] = r
    return rows


def replay_case(rr):
    starts = [h for t in (28, 48) for h in rr.post[t]]
    return rr.net.links, rr.net.motors, rr.net.base, starts, rr.cues


def scalar_model(machine):
    # Store only defined points. Reading at an unvisited z is out of scope.
    # Run-length coding preserves holes in the reachable set.
    runs = []
    for z, answers in sorted(machine.labels.items()):
        if runs and z == runs[-1][1]+1 and answers == runs[-1][2]:
            runs[-1][1] = z
        else:
            runs.append([z, z, answers])
    formula = dict(diagonal=machine.diagonal, alphabet=list(scalar.ALPHABET),
                   bias=list(machine.weights.values()), cues=machine.rr.cues, winners=runs)
    return dict(dimension=1, formula=formula, starts=machine.start, row=machine.axis,
                mode=machine.mode, classes=int(machine.r['classes']))


def witness(rr, pair, word, model, scalar_machine=None):
    """Replay *both* polarities of an actual shortest split with the old observer."""
    raw, zs = list(rr.post[(28, 48)[pair]]), model['starts'][2*pair:2*pair+2]
    require(len(word) % 2 == 1, 'malformed history')
    actions = []
    for i in range(0, len(word), 2):
        cue = int(word[i])
        offered = [rr.advance(h, rr.cues[cue]) for h in raw]
        answers = list(map(rr.winner, offered))
        last = i+1 == len(word)
        require((answers[0] != answers[1]) == last, 'invalid historical split')
        pay = None if last else {'-': 12, '+': 84, '.': 48}[word[i+1]]
        actions.append(answers)
        target = answers[0] if pay == 84 else 5-answers[0] if pay == 12 else 0
        require(target in (0, 5), 'unavailable payment')
        next_raw, next_z = [], []
        for h, z, a in zip(offered, zs, answers, strict=True):
            f = scalar.price(a, target)
            require(last or pay == f, 'incorrect shared feedback')
            q = rr.advance(h, [f])
            if scalar_machine is None:
                choice, out = reduction.offer(model['formula'], z, cue, target)
                projected = reduction._project(model['formula'], model['rows'], q)
            else:
                choice = scalar_machine.labels[z][cue]
                out = scalar_machine.edges[z][2*cue + target//5]
                projected = scalar_machine.read(q)
            require(choice == a and projected == out, 'failed raw-to-formula replay')
            next_raw.append(q)
            next_z.append(out)
        raw, zs = next_raw, next_z
    return dict(word=word, offers=len(actions), actions=actions)


def extract(work, people, selected, rows):
    rr = {key: scalar.Replay(people[key]) for key in selected}
    rest = [key for key, r in rows.items() if r['mode'] == 'unknown']
    require(len(rest) == 215, 'residual cohort')
    models = dict(zip(rest, reduction.analyze([replay_case(rr[k]) for k in rest],
                                               compile_helper(work, 'witness'), refine=True), strict=True))
    cases, formulas = [], {}
    for key, paths in selected.items():
        p, reader = people[key], rr[key]
        machine = None
        if key in models:
            model = models[key]
        else:
            machine = scalar.Machine(reader, rows[key])
            model = scalar_model(machine)
        splits = [witness(reader, j, path, model, machine) if path else None
                  for j, path in enumerate(paths)]
        formula = model.pop('formula')
        index = digest(formula)
        require(encode(formulas.setdefault(index, formula)) == encode(formula), 'formula collision')
        cases.append(dict(origin=p.seed, uid=p.uid, family=p.family, width=p.n,
                          first_pass=rows[key]['mode'], id=index, splits=splits, model=model))
    return dict(cases=cases, formulas=formulas)


def histogram(items):
    return {str(k): v for k, v in sorted(Counter(items).items())}


def summarize(data, counts):
    cases = data['cases']
    residual = [c for c in cases if c['first_pass'] == 'unknown']
    early = [c for c in cases if c['first_pass'] != 'unknown']
    models = [c['model'] for c in residual]
    low = [m['coordinate_lower'] for m in models]
    groups = Counter(c['id'] for c in cases)
    return dict(
        scope='Detached W32, four post-gap starts, family cue pairs and earned payments only. '
              'Exact action output. No claim about full scores, ecology, learning or optimal dimension.',
        assigned=512, populated=128, members=34215, gap_pairs=dict(sorted(counts.items())),
        divergent_members=len(cases), divergent_origins=len({c['origin'] for c in cases}),
        immediate_members=sum(any(s and s['offers'] == 1 for s in c['splits']) for c in cases),
        initial_templates=histogram(c['first_pass'] for c in cases),
        scalar_class_range=[f(c['model']['classes'] for c in early) for f in (min, max)],
        residual_members=len(residual), residual_origins=len({c['origin'] for c in residual}),
        residual_methods=histogram(m.get('method', 'rank') for m in models),
        residual_dimensions=histogram(m['dimension'] for m in models),
        residual_lower_bounds=histogram(low),
        residual_bounds_equal=sum(k == m['dimension'] for k, m in zip(low, models, strict=True)),
        residual_witnesses=sum(len(m['witnesses']) for m in models),
        residual_formulas=len({c['id'] for c in residual}),
        dimensions=histogram(c['model']['dimension'] for c in cases),
        formula_records=len(groups), shared_records=sum(n > 1 for n in groups.values()),
        common=[dict(id=k, members=n) for k, n in sorted(groups.items(), key=lambda x: (-x[1], x[0]))[:5]])


def build(engine='dense', catalog=False):
    require(engine in ('dense', 'native'), 'unrecognized W32 engine')
    with TemporaryDirectory() as name:
        work = Path(name).resolve()
        require(not work.is_relative_to(archive.ROOT), 'choose a temporary directory outside the checkout')
        people = prepare(work)
        screen(work, engine)
        selected, counts = select(work, people)
        rows = classify(work, people, selected)
        data = extract(work, people, selected, rows)
    require(digest(data) == REFERENCE, 'reconstructed W32 formulas differ from reviewed reference')
    result = dict(backend='cpu', engine=engine, panel=PANEL, ledger=GAPS, initial_matrix=MACHINES,
                  catalog_sha256=digest(data), summary=summarize(data, counts))
    if catalog:
        result['catalog'] = data
    return result


REFERENCE = 'ba71ff6d645187c1b55c6a0fa7f5274c0229b5efad3a3085b9a040ca623dee6e'


def find(source, case=None, formula=None, dimension=None, residual=False, limit=5):
    """Match only the reviewed catalog. SHA-256 integrity alone does not establish provenance."""
    require(isinstance(source, dict) and 'catalog' in source, 'use a W32 --catalog output')
    require(source.get('panel') == PANEL and source.get('ledger') == GAPS and
            source.get('initial_matrix') == MACHINES and
            source.get('catalog_sha256') == digest(source['catalog']) == REFERENCE,
            'catalog does not match the reviewed W32 reconstruction')
    require(1 <= limit <= 824, 'limit must be 1 through 824')
    data = source['catalog']
    require(formula is None or formula in data['formulas'], 'formula outside this catalog')
    hits = [c for c in data['cases']
            if (case is None or list(case) == [c['origin'], c['uid']])
            and (formula is None or c['id'] == formula)
            and (dimension is None or c['model']['dimension'] == dimension)
            and (not residual or c['first_pass'] == 'unknown')]
    shown, sizes = hits[:limit], []
    for c in shown:
        if c['first_pass'] == 'unknown' and c['model']['dimension'] == 1:
            size = reduction.scalar_size(dict(c['model'], formula=data['formulas'][c['id']]))
            sizes.append(dict(origin=c['origin'], uid=c['uid'], **size))
    return dict(scope='824 divergent W32 members only. An absent hit says nothing about other histories.',
                reference=REFERENCE, status='MATCH' if hits else 'NO_INDEX_MATCH', matched=len(hits),
                origins=len({c['origin'] for c in hits}), cases=shown,
                new_scalar_sizes=sizes, formulas={c['id']: data['formulas'][c['id']] for c in shown})
