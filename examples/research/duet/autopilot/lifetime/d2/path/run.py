"""Re-score the frozen association histories. No native build or population execution."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

from ...association import run as source
from . import stages as s

HERE = Path(__file__).parent
PLAN = 'fc1adeff5d72212a69f04b0dd8ca2e505e79f749896eb4cdb79a16d6de71280e'
REFERENCE = 'c5694dbe8c325b3217e4bb07a45a39658248028be1baa3f8412ad2d9b9320a1f'
check, task = source.check, source.task
GROUPS = {'either': 'either_gap', 'both': 'both_gaps'}
AXES = ('cue_2', 'cue_6', 'cue_7', 'outcome_3', 'outcome_7', 'cue_gap', 'outcome_gap')


def reference():
    raw = (source.HERE/'results.json').read_bytes()
    check(source.digest(raw) == REFERENCE and source.digest((HERE/'PLAN.md').read_bytes()) == PLAN,
          'reference or registration drift')
    ref = json.loads(raw)
    check(source.digest((source.HERE/'PLAN.md').read_bytes()) == ref['plan_sha256']
          and task.controls() == ref['controls'], 'assignment or control drift')
    return ref


def path(model, other, state, sequence):
    """Check both readers at every scalar update, including both query readings."""
    history = [state]
    copy = state
    for value in sequence:
        state = model.step(state, value, False)
        copy = other.advance(copy, (value,))
        check(state == copy, 'intermediate state disagreement')
        history.append(state)
    return history


def histories(model, other, cues):
    # The six-update path is an immutable prefix of the seven-update path.
    tapes = []
    for case in task.HISTORIES:
        sequence = task.history(cues, *case, 7)
        check(sequence[:-1] == task.history(cues, *case, 6), 'non-nested histories')
        tapes.append(path(model, other, model.initial, sequence))
    return list(zip(*tapes, strict=True))


def questions(model, other, states, cues):
    mid, answers, reset = [], [], []
    for state in states[-1]:
        for cue in cues:
            _, first, final = path(model, other, state, cue)
            scores = model.score(final)
            result = source.native.winner(scores), final, scores
            check(source.query(model, tuple(list(state)), cue) == result, 'sham disagreement')
            source.verify_query(other, state, cue, result)
            empty = source.query(model, (0,)*model.n, cue)
            source.verify_query(other, other.zero, cue, empty)
            mid.append(first)
            answers.append(result)
            reset.append(empty)
    check(reset == reset[:2]*4, 'reset retained information')
    return mid, answers, reset


def indicators(flags, reason, observed):
    yield 'failure', s.failure(flags)
    yield 'full', reason
    for axis, n in observed.items():
        yield 'visible', f'{axis}_{n}'


class Table:
    def __init__(self):
        self.people = Counter()
        self.origins = defaultdict(set)

    def put(self, case, seed, indicator):
        key = (*case, *indicator)
        self.people[key] += 1
        self.origins[key].add(seed)

    def reach(self, case, seed, flags):
        for name, value in flags.items():
            if value:
                self.put(case, seed, ('reach', name))

    def rows(self):
        for cue in task.CUES:
            for gap in (6, 7, 'either', 'both'):
                labels = {'reach': s.STAGES+s.DIRECTIONS}
                if isinstance(gap, int):
                    labels.update(failure=s.STAGES+('pass',), full=s.full_categories(gap),
                                  visible=[f'{axis}_{n}' for axis in AXES for n in range(3)])
                for part, keys in labels.items():
                    for name in keys:
                        key = cue, gap, part, name
                        yield dict(cues=cue, gap=gap, measure=part, stage=name,
                                   members=self.people[key], origins=len(self.origins[key]))


def generate():
    prior = reference()
    raw = (source.DATA/'summary.json').read_bytes()
    check(source.digest(raw) == source.ROSTER_SHA256 == prior['roster_sha256'], 'roster summary')
    trace, classes = sha256(), sha256()
    assignments, table = {}, Table()
    totals = {cue: {key: source.Totals() for key in ('6','7','either_gap','both_gaps','reset')}
              for cue in task.CUES}
    queries, people = 0, 0
    for seed, caps in source.roster(source.capture.panel(), json.loads(raw)['sha256'], assignments):
        for cap in caps:
            people += 1
            model, other = source.readers(cap)
            for cue, signals in task.CUES.items():
                states = histories(model, other, signals)
                flags, original, cold = [], [], None
                for gap in task.GAPS:
                    cut = states[:8+gap]
                    mid, answers, erased = questions(model, other, cut, signals)
                    queries += len(answers)
                    trace.update(source.emit((seed, model.uid, cue, gap, answers, erased)))
                    check(cold is None or cold == erased, 'gap-dependent reset')
                    cold = erased
                    counts, known = source.measure(answers)
                    totals[cue][str(gap)].add(seed, known, counts)
                    original.append(known)
                    f, reason, seen = s.classify(model, cut, mid, answers)
                    check((f['winner'], f['strict_change'], f['strict_pair'], f['complete']) ==
                          (known['changed'], known['unique_change'], known['unique_correct_pair'],
                           known['strict']), 'published endpoint drift')
                    flags.append(f)
                    classes.update(source.emit((seed, model.uid, cue, gap, f, reason, seen)))
                    table.reach((cue, gap), seed, f)
                    for item in indicators(f, reason, seen):
                        table.put((cue, gap), seed, item)
                counts, erased_flags = source.measure(cold)
                check(not erased_flags['changed'] and counts['correct'] <= 4, 'reset control')
                totals[cue]['reset'].add(seed, erased_flags, counts)
                for label, fn in (('either', any), ('both', all)):
                    combined = {k: fn(r[k] for r in flags) for k in flags[0]}
                    table.reach((cue, label), seed, combined)
                    totals[cue][GROUPS[label]].add(seed, {k: fn(r[k] for r in original) for k in original[0]})
    check(people == prior['members'] == 34215 and assignments == prior['assignments']
          and queries == prior['ordinary_queries'] == prior['reset_queries'] == prior['sham_queries_matched']
          and 2*queries == prior['two_reader_queries_matched'] and trace.hexdigest() == prior['answers_sha256'],
          'coverage or original answer digest')
    reproduced = {cue: {key: t.report(people) for key, t in sub.items()} for cue, sub in totals.items()}
    check(reproduced == prior['conditions'], 'association aggregate disagreement')
    return list(table.rows()), classes.hexdigest()


def encode(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('ascii')


def assess(rows, prior):
    expected = list(Table().rows())
    for row, key in zip(rows, expected, strict=True):
        check(row == dict(key, members=row['members'], origins=row['origins'])
              and 0 <= row['origins'] <= min(128, row['members']) <= prior['members']
              and row['members'] <= prior['members'] and bool(row['origins']) == bool(row['members']),
              'table identity or denominator')
    predictions = {}
    for cue in task.CUES:
        predictions[cue] = {}
        for gap in (6, 7, 'either', 'both'):
            subset = [r for r in rows if (r['cues'], r['gap']) == (cue, gap)]
            reach = {r['stage']: r for r in subset if r['measure'] == 'reach'}
            old = prior['conditions'][cue][str(gap) if isinstance(gap, int) else GROUPS[gap]]
            for field in ('members', 'origins'):
                for name, key in (('winner','changed'), ('strict_change','unique_change'),
                                  ('strict_pair','unique_correct_pair'), ('complete','strict')):
                    check(reach[name][field] == old[field][key], 'published totals')
                counts = [reach[name][field] for name in s.STAGES]
                check(counts == sorted(counts, reverse=True), 'non-nested reach')
            if not isinstance(gap, int):
                continue
            def values(section):
                return {r['stage']: r['members'] for r in subset if r['measure'] == section}
            weak, full, visible = map(values, ('failure', 'full', 'visible'))
            n = prior['members']
            for k in s.STAGES:
                n -= weak[k]
                check(n == reach[k]['members'], 'failure accounting')
            check(weak['pass'] == full['pass'] == n and sum(full.values()) == prior['members'],
                  'strict classification')
            for axis in AXES:
                check(sum(visible[f'{axis}_{i}'] for i in range(3)) == prior['members'], 'axis accounting')
            surviving = reach['after_query']['members']
            votes, changed = reach['relative_votes']['members'], reach['winner']['members']
            blocked = sum(full[k] for k in ('signs', 'relative_votes', 'inseparable'))
            predictions[cue][str(gap)] = dict(motor_majority=2*votes > surviving,
                                             winner_loss_majority=2*(votes-changed) > votes,
                                             distinct_hidden_without_threshold=blocked,
                                             any_without_threshold=blocked > 0)
    return predictions


def render(replay):
    prior = reference()
    if replay:
        rows, trace = generate()
    else:
        trace = json.loads((HERE/'results.json').read_bytes())['classification_sha256']
        with (HERE/'stages.csv').open(encoding='ascii') as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for key in ('members', 'origins', 'gap'):
                if row[key].isdigit():
                    row[key] = int(row[key])
    check(len(bytes.fromhex(trace)) == 32, 'classification digest')
    raw = encode(rows)
    report = dict(plan_sha256=PLAN, association_sha256=REFERENCE, answers_sha256=prior['answers_sha256'],
                  classification_sha256=trace, stages_sha256=source.digest(raw),
                  assignments=prior['assignments'], members=prior['members'],
                  predictions=assess(rows, prior))
    return {'stages.csv': raw, 'results.json': (json.dumps(report, indent=2, sort_keys=True)+'\n').encode()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true', help='reconstruct every intermediate state from the roster')
    args = cli.parse_args()
    for name, body in render(args.replay).items():
        check(body == (HERE/name).read_bytes(), 'different '+name)
    print('Archived diagnostic matched.')
