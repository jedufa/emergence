"""Reproduce the frozen readouts before auditing exact repeats and altered tapes."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

from ..tree import models, run as tree
from ..magnitude import run as magnitude

HERE = Path(__file__).parent
PLAN = '75a5e26680a50fcba183762d2feda30ed486bb9a3e5a2aff8d6e01b7105be900'
PRIOR = '0b4f64cfe72709cebc0ef20707f6d3de2e6fbe8bd48c2e7153bc88ca309725a2'
check, src, task = tree.check, tree.src, tree.task
METHODS = ('tree', 'quadratic', 'nearest')
PAIRS = ((24, 72), (18, 78), (30, 66))
FILLERS = (48, 36, 60)
ARMS = {f'{a}_{b}_{f}': (a, b, f) for a, b in PAIRS for f in FILLERS if (a, b, f) != (24, 72, 48)}
SETS = dict(timing=('timing',), outcomes=('outcomes',), near32=('timing', 'outcomes'))
SETS.update({k: (k,) for k in ARMS})
SETS.update(cue_only=tuple(k for k, (_, _, f) in ARMS.items() if f == 48),
            filler_only=tuple(k for k, (a, _, _) in ARMS.items() if a == 24),
            combined=tuple(k for k, (a, _, f) in ARMS.items() if a != 24 and f != 48),
            changed128=tuple(ARMS), all160=('timing', 'outcomes', *ARMS))
STRATA = ('seen', 'mixed', 'new')
MARKERS = ('fit', 'perfect', 'collision_free') + tuple(f'{k}_{s}' for k in ('fit', 'perfect') for s in STRATA)
SCORES = ('seen_asked', 'seen_correct', 'new_asked', 'new_correct')


def prior():
    raw = (tree.HERE/'results.json').read_bytes()
    check(src.digest(raw) == PRIOR and src.digest((HERE/'PLAN.md').read_bytes()) == PLAN,
          'previous receipt or registration drift')
    return tree.verify(json.loads(raw))


def tapes(cue, a, b, filler):
    cues = ((a, a), (b, b)) if cue == 'level' else ((a, b), (b, a))
    for gap in task.GAPS:
        for first, low_first, question in task.QUESTIONS:
            left, right = (12, 84) if low_first else (84, 12)
            yield (*cues[first], left, filler, *cues[1-first], right, *((filler,)*gap), *cues[question])


def changed(reader, cue, arm):
    result = []
    for tape in tapes(cue, *arm):
        h = reader.model.initial
        for x in tape:
            h = reader.step(h, x)  # checks the other reader at every unique step
        check(h == reader.other.advance(reader.model.initial, tape), 'whole tape drift')
        result.append(h)
    return result


def frozen(reader, cue, seed, points, digest):
    rules, proof = models.fit(points, magnitude.LABEL)
    trials = tree.transfer(reader, task.CUES[cue])
    limits = tree.possible(points, trials)
    outcomes = {m: tree.evaluate(m, rule, trials) for m, rule in rules.items()}
    digest.update(src.emit((seed, reader.model.uid, cue, rules, proof, limits, outcomes)))
    return rules, dict(timing=trials[0]+trials[1], outcomes=trials[2]+trials[3])


def summarize(train, vectors, hits):
    """Repeated questions count each time. Membership ignores target and tape identity."""
    known = set(train)
    flags = [x in known for x in vectors]
    group = 'seen' if all(flags) else 'mixed' if any(flags) else 'new'
    seen = sum(flags)
    correct = sum(hit and repeat for hit, repeat in zip(hits, flags, strict=True))
    return group, (seen, correct, len(flags)-seen, sum(hits)-correct)


class Table(magnitude.Counts):
    def __init__(self):
        super().__init__()
        self.totals = Counter()

    def add_case(self, seed, points, vectors, hits):
        check(len(hits) % 16 == 0 and hits, 'incomplete trial')
        targets = magnitude.TARGET*(1+len(hits)//16)
        possible = magnitude.distinct(points+vectors, targets)
        group, scores = summarize(points, vectors, hits)
        perfect = all(hits)
        check(possible or not perfect, 'success despite an opposed collision')
        self.add(seed, 'collision_free', possible)
        for key, event in (('fit', True), ('perfect', perfect)):
            self.add(seed, key, event)
            self.add(seed, f'{key}_{group}', event)
        self.totals.update(dict(zip(SCORES, scores, strict=True)))

    def row(self, cue, method, test):
        row = dict(cue=cue, method=method, comparison=test)
        for k in MARKERS:
            row[k] = self.members[k]
            row[k+'_origins'] = len(self.origins[k])
        row.update({k:self.totals[k] for k in SCORES})
        return row


def sample(reader, points, cue, seed, tables, fits, audit):
    if not magnitude.distinct(points):
        return
    rules, trials = frozen(reader, cue, seed, points, fits)
    check(changed(reader, cue, (24, 72, 48)) == points, 'training construction')
    trials.update({k: changed(reader, cue, arm) for k, arm in ARMS.items()})
    for method, rule in rules.items():
        answers = {k: [models.vote(method, rule, h) == y
                       for h, y in zip(group, magnitude.LABEL, strict=True)]
                   for k, group in trials.items()}
        for name, keys in SETS.items():
            vectors = [v for k in keys for v in trials[k]]
            hits = [v for k in keys for v in answers[k]]
            tables[cue, method, name].add_case(seed, points, vectors, hits)
        audit.update(src.emit((seed, reader.model.uid, cue, method, trials, answers)))


def predictions(rows):
    near = rows['order', 'nearest', 'near32']
    far = rows['order', 'nearest', 'changed128']
    return dict(some_seen_only=near['perfect_seen'] > 0,
                some_new=near['perfect_mixed'] + near['perfect_new'] > 0,
                fewer_nearest=far['perfect'] < 207,
                no_all160=not any(row['perfect'] for row in rows.values() if row['comparison'] == 'all160'))


def keys():
    return [(cue, method, test) for cue in task.CUES for method in METHODS for test in SETS]


def verify(rows, summary):
    before = prior()
    check(list(rows) == keys() and summary['predictions'] == predictions(rows), 'rows or predictions')
    check(summary['plan_sha256'] == PLAN and summary['tree_sha256'] == PRIOR
          and summary['fits_sha256'] == before['fits_sha256']
          and summary['assignments'] == before['assignments'] and summary['members'] == before['members'],
          'reference mismatch')
    for (cue, method, test), row in rows.items():
        previous = before['conditions'][cue]['methods'][method]
        for extra, field in (('', 'members'), ('_origins', 'origins')):
            check(row['fit'+extra] == previous['fit'][field]
                  and 0 <= row['perfect'+extra] <= row['collision_free'+extra] <= row['fit'+extra],
                  'cohort or bound')
            if test in ('timing', 'outcomes', 'near32'):
                label = dict(timing='both_gaps', outcomes='both_amplitudes', near32='all_tests')[test]
                check(row['perfect'+extra] == previous['transfer'][label][field], 'prior transfer count')
        for key in ('fit', 'perfect'):
            check(sum(row[f'{key}_{s}'] for s in STRATA) == row[key], 'repeat partition')
        for s in STRATA:
            check(row[f'perfect_{s}'] <= row[f'fit_{s}'] and
                  row[f'perfect_{s}_origins'] <= row[f'fit_{s}_origins'], 'stratum bounds')
        for key in SETS[test]:
            single = rows[cue, method, key]
            check(row['perfect'] <= single['perfect'] and row['collision_free'] <= single['collision_free'],
                  'pooled bound')
        for marker in MARKERS:
            check(0 <= row[marker+'_origins'] <= row[marker], 'origin counts')
        check(row['seen_asked'] + row['new_asked'] == 16*len(SETS[test])*row['fit']
              and 0 <= row['seen_correct'] <= row['seen_asked']
              and 0 <= row['new_correct'] <= row['new_asked'], 'question totals')
        for s in ('seen', 'new'):
            n = 16*len(SETS[test])
            check(row[f'fit_{s}']*n + row['fit_mixed'] <= row[f'{s}_asked']
                  and row[f'perfect_{s}']*n + row['perfect_mixed'] <= row[f'{s}_correct'],
                  'stratum question counts')
        if test == 'near32':
            check(row['seen_correct'] + row['new_correct'] == previous['correct'], 'prior score drift')
        for k in SCORES:
            check(row[k] == sum(rows[cue, method, j][k] for j in SETS[test]), 'pooled scores')
    return summary


def generate():
    prior()
    raw = (src.DATA/'summary.json').read_bytes()
    check(src.digest(raw) == src.ROSTER_SHA256, 'roster reference drift')
    assignments, tables = {}, {k:Table() for k in keys()}
    fits, audit = sha256(), sha256()
    members = 0
    for seed, caps in src.roster(src.capture.panel(), json.loads(raw)['sha256'], assignments):
        for cap in caps:
            members += 1
            reader = magnitude.Reader(cap)
            for name, cues in task.CUES.items():
                points = reader.trial(cues, task.GAPS)
                sample(reader, points, name, seed, tables, fits, audit)
    rows = {k:v.row(*k) for k, v in tables.items()}
    summary = dict(plan_sha256=PLAN, tree_sha256=PRIOR, assignments=assignments,
                   members=members, fits_sha256=fits.hexdigest(), audit_sha256=audit.hexdigest(),
                   predictions=predictions(rows))
    return rows, summary


def render(replay):
    if replay:
        rows, summary = generate()
    else:
        summary = json.loads((HERE/'results.json').read_bytes())
        rows = {}
        with (HERE/'scores.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['cue'], row['method'], row['comparison']
                check(key not in rows, 'duplicate count row')
                rows[key] = {k:v if k in ('cue', 'method', 'comparison') else int(v) for k, v in row.items()}
    verify(rows, summary)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=next(iter(rows.values())).keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows.values())
    raw = stream.getvalue().encode()
    if replay:
        summary['scores_sha256'] = src.digest(raw)
    check(src.digest(raw) == summary['scores_sha256'], 'score table drift')
    return {'scores.csv': raw, 'results.json': (json.dumps(summary, sort_keys=True, indent=2)+'\n').encode()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true', help='reconstruct states and every fitted model')
    args = cli.parse_args()
    for name, body in render(args.replay).items():
        check(body == (HERE/name).read_bytes(), 'aggregate or audit drift')
    print('Novelty comparisons matched.')
