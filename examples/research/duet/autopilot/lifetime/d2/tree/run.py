"""Fit once on two original delays and separately score four fixed input changes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from ..magnitude import run as earlier
from ..path import stages
from . import models

HERE = Path(__file__).parent
PLAN = 'a5468aa78450f35f8287887501c026bea8a97239c5b359a0dc5c82cc59a7e55b'
PRIOR = '9529b20312dfb0b2c372efb7825261c4fd7320c8be1ca66fb7382d3f7697082a'
check, src, task = earlier.check, earlier.src, earlier.task
METHODS = ('tree', 'shallow', 'fallback', 'quadratic', 'nearest')
SUBSETS = dict(gap_5=(0,), gap_8=(1,), amplitude_6=(2,), amplitude_7=(3,),
               both_gaps=(0, 1), both_amplitudes=(2, 3), all_tests=(0, 1, 2, 3))


def prior():
    raw = (earlier.HERE/'results.json').read_bytes()
    check(src.digest(raw) == PRIOR and src.digest((HERE/'PLAN.md').read_bytes()) == PLAN,
          'previous receipt or registration drift')
    check(task.GAPS == (6, 7) and task.TARGETS == (5, 0, 0, 5, 0, 5, 5, 0), 'task drift')
    return earlier.verify(json.loads(raw))


def transfer(reader, cues):
    shifted = reader.trial(cues, (5, 8))
    changed = reader.trial(cues, (6, 7), (24, 72))
    return shifted[:8], shifted[8:], changed[:8], changed[8:]


def possible(points, trials):
    """Test for conflicting targets in each union, including between new trials."""
    return {name: earlier.distinct(points + [x for i in indices for x in trials[i]],
                                   earlier.TARGET + task.TARGETS*len(indices))
            for name, indices in SUBSETS.items()}


def evaluate(method, rule, trials):
    hits = [[models.vote(method, rule, x) == y
             for x, y in zip(group, earlier.LABEL[:8], strict=True)] for group in trials]
    passed = {key: all(all(hits[i]) for i in indices) for key, indices in SUBSETS.items()}
    return passed, sum(map(sum, hits))


class Table(earlier.Counts):
    def __init__(self):
        super().__init__()
        self.correct = Counter()
        self.shapes = set()

    def record(self, seed, method, passes, correct):
        self.add(seed, (method, 'fit'), True)
        self.correct[method] += correct
        for test, passed in passes.items():
            self.add(seed, (method, test), passed)

    def report(self):
        methods = {}
        for m in METHODS:
            methods[m] = dict(fit=self.cell((m, 'fit')),
                              transfer={k: self.cell((m, k)) for k in SUBSETS},
                              correct=self.correct[m], questions=32*self.members[m, 'fit'])
        return dict(methods=methods, quadratic_impossible=self.cell('impossible'),
                    tree_sizes=[dict(depth=d, leaves=l, **self.cell((d, l)))
                                for d, l in sorted(self.shapes)],
                    collision_free={k: self.cell(k) for k in SUBSETS})


def sample(reader, points, cue, seed, table, digest):
    if not earlier.distinct(points):
        return
    rules, proof = models.fit(points, earlier.LABEL)
    shape = models.tree_size(rules['tree'])
    table.shapes.add(shape)
    table.add(seed, shape, True)
    table.add(seed, 'impossible', proof[0] == 'cancellation')
    # No held-out trials are available to fit or break ties.
    trials = transfer(reader, task.CUES[cue])
    limits = possible(points, trials)
    for name, allowed in limits.items():
        table.add(seed, name, allowed)
    outcomes = {}
    for method, rule in rules.items():
        passes, correct = evaluate(method, rule, trials)
        check(all(limits[key] or not flag for key, flag in passes.items()), 'impossible transfer')
        table.record(seed, method, passes, correct)
        if method == 'tree':
            table.record(seed, 'shallow' if shape[0] <= 2 else 'fallback', passes, correct)
        outcomes[method] = passes, correct
    digest.update(src.emit((seed, reader.model.uid, cue, rules, proof, limits, outcomes)))


def predictions(conditions):
    def any_member(method, test):
        return any(test(b['methods'][method])['members'] for b in conditions.values())
    return dict(depth_two=any_member('shallow', lambda x: x['fit']),
                quadratic=any_member('quadratic', lambda x: x['fit']),
                none_transfer_all=not any(any_member(m, lambda x: x['transfer']['all_tests'])
                                          for m in METHODS))


def verify(result):
    previous = prior()
    check(result['plan_sha256'] == PLAN and result['magnitude_sha256'] == PRIOR
          and result['assignments'] == previous['assignments']
          and result['members'] == previous['members'], 'reference cohort mismatch')
    conditions = result['conditions']
    check(set(task.CUES) == set(conditions) and result['predictions'] == predictions(conditions),
          'cue sets or predictions')
    for cue, block in conditions.items():
        cohort = previous['conditions'][cue]['screen']['raw_joint']
        methods = block['methods']
        check(set(methods) == set(METHODS)
              and methods['tree']['fit'] == methods['nearest']['fit'] == cohort
              and methods['quadratic']['fit']['members'] + block['quadratic_impossible']['members']
              == cohort['members'], 'fitted cohort')
        for subset, shallow in [('shallow', True), ('fallback', False)]:
            check(methods[subset]['fit']['members'] ==
                  sum(x['members'] for x in block['tree_sizes'] if (x['depth'] <= 2) == shallow),
                  'tree size counts')
        check(all(1 <= x['depth'] < x['leaves'] <= min(16, 2**x['depth'])
                  for x in block['tree_sizes']), 'tree dimensions')
        limits = block['collision_free']
        check(set(limits) == set(SUBSETS), 'collision coverage')
        for field in ('members', 'origins'):
            check(all(0 <= limits['all_tests'][field] <= value[field] <= cohort[field]
                      for value in limits.values()), 'pooled collision limits')
        check(methods['tree']['correct'] == methods['shallow']['correct'] + methods['fallback']['correct']
              and methods['tree']['questions'] == methods['shallow']['questions'] + methods['fallback']['questions'],
              'subgroup score totals')
        for method, fit in methods.items():
            transfer = fit['transfer']
            check(0 <= fit['correct'] <= fit['questions'] == 32*fit['fit']['members']
                  and set(transfer) == set(SUBSETS), 'transfer coverage')
            for field in ('members', 'origins'):
                check(0 <= fit['fit'][field] <= cohort[field]
                      and all(0 <= transfer['all_tests'][field] <= transfer[k][field] <=
                              min(limits[k][field], fit['fit'][field]) for k in SUBSETS),
                      'transfer bounds')
            if method == 'tree':
                for key in SUBSETS:
                    check(transfer[key]['members'] ==
                          sum(methods[m]['transfer'][key]['members'] for m in ('shallow', 'fallback')),
                          'subgroup transfer totals')
    return result


def generate():
    before = prior()
    raw = (src.DATA/'summary.json').read_bytes()
    check(src.digest(raw) == src.ROSTER_SHA256, 'roster reference drift')
    assignments, cases = {}, {k: Table() for k in task.CUES}
    screens = {k: earlier.Counts() for k in task.CUES}
    classes, proofs, fits = sha256(), sha256(), sha256()
    members = 0
    for seed, caps in src.roster(src.capture.panel(), json.loads(raw)['sha256'], assignments):
        for cap in caps:
            members += 1
            reader = earlier.Reader(cap)
            for name, cues in task.CUES.items():
                points = []
                for gap, states, mid, answers in reader.tapes(cues, task.GAPS):
                    f, reason, seen = stages.classify(reader.model, states, mid, answers)
                    classes.update(src.emit((seed, reader.model.uid, name, gap, f, reason, seen)))
                    points.extend(v for _, v, _ in answers)
                earlier.sample(reader, points, name, seed, screens[name], proofs)
                sample(reader, points, name, seed, cases[name], fits)
    check(classes.hexdigest() == before['classification_sha256']
          and proofs.hexdigest() == before['certificates_sha256']
          and {k:v.report() for k, v in screens.items()} == before['conditions'], 'earlier replay drift')
    conditions = {k:v.report() for k, v in cases.items()}
    return verify(dict(plan_sha256=PLAN, magnitude_sha256=PRIOR, assignments=assignments,
                       members=members, conditions=conditions, predictions=predictions(conditions),
                       fits_sha256=fits.hexdigest()))


def render():
    return (json.dumps(generate(), sort_keys=True, indent=2)+'\n').encode()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true', help='reconstruct states and every fitted model')
    args = cli.parse_args()
    saved = (HERE/'results.json').read_bytes()
    verify(json.loads(saved))
    if args.replay:
        check(render() == saved, 'aggregate or fit drift')
    print('Nonlinear comparisons matched.')
