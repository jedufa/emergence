"""Fit at most one rule per family and member. Do not select or refit on transfer trials."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from ..path import run as earlier
from . import separator

HERE = Path(__file__).parent
PLAN = 'f0e1f178cfaf1b704d0b5e3e3696f97d30eb6edf8cdd9ff882af58a4b325d224'
src, task, check = earlier.source, earlier.task, earlier.check
TARGET = task.TARGETS*2
LABEL = tuple(1 if t == 5 else -1 for t in TARGET)
METHODS = ('native', 'raw_over_48', 'threshold', 'single_row', 'affine')
SCREENS = ('raw_6', 'raw_7', 'raw_both_separate', 'lost_when_pooled', 'raw_joint',
           'sign_joint', 'affine_impossible')
CHECKS = ('fit', 'gap_5', 'gap_8', 'both_gaps', 'amplitude_6', 'amplitude_7', 'both_amplitudes', 'all_tests')


def distinct(points, target=TARGET):
    values = list(zip(points, target, strict=True))
    return {p for p, t in values if t == 0}.isdisjoint(p for p, t in values if t == 5)


class Reader:
    """Cache only exactly identical updates and scores within a fixed individual."""
    def __init__(self, cap):
        self.model, self.other = src.readers(cap)
        self.steps, self.answers = {}, {}

    def step(self, h, x):
        key = h, x
        if key not in self.steps:
            after = self.model.step(h, x, False)
            check(after == self.other.advance(h, (x,)), 'update mismatch')
            self.steps[key] = after
        return self.steps[key]

    def answer(self, h):
        if h not in self.answers:
            scores = self.model.score(h)
            winner, _, other = self.other.choose(h)
            check(tuple(other) == scores and src.native.winner(scores) == winner, 'score mismatch')
            self.answers[h] = (winner, h, scores)
        return self.answers[h]

    def tapes(self, cues, gaps, outcomes=(12, 84)):
        histories = []
        for first, low_first in task.HISTORIES:
            readings = list(task.history(cues, first, low_first, max(gaps)))
            readings[2], readings[6] = outcomes[1-low_first], outcomes[low_first]
            series = [self.model.initial]
            for x in readings:
                series.append(self.step(series[-1], x))
            histories.append(series)
        rows = list(zip(*histories, strict=True))
        for gap in gaps:
            states = rows[:8+gap]
            mid, answers = [], []
            for h in states[-1]:
                for a, b in cues:
                    first = self.step(h, a)
                    mid.append(first)
                    answers.append(self.answer(self.step(first, b)))
            yield gap, states, mid, answers

    def trial(self, cues, gaps, outcomes=(12, 84)):
        return [v for _, _, _, answers in self.tapes(cues, gaps, outcomes) for _, v, _ in answers]


def seven(reader, state, rule):
    """Integer-scaled seven-action votes. None means x/48, zero means native signs."""
    if rule is None:
        values, scale = state, 48
    else:
        values = tuple(int(x > rule)-int(x < -rule) for x in state)
        scale = 1
    model, other = reader.model, reader.other
    scores = tuple(scale*b+sum(x*w for x, w in zip(values, row, strict=True))
                   for b, row in zip(model.base, model.motor, strict=True))
    independently = [scale*b for b in other.base]
    for x, motor in zip(values, other.motors, strict=True):
        for k, w in enumerate(motor):
            independently[k] += x*w
    check(tuple(independently) == scores and (rule != 0 or scores == model.score(state)), 'vote drift')
    return scores


def hits(reader, points, method, rule):
    if method in ('affine', 'single_row'):
        return [y*separator.evaluate(rule, h) > 0 for h, y in zip(points, LABEL, strict=True)]
    outcomes = []
    for h, t in zip(points, TARGET, strict=True):
        scores = seven(reader, h, rule)
        outcomes.append(scores[t] == max(scores) and scores.count(scores[t]) == 1)
    return outcomes


def fit(reader, points):
    rules = {}
    if all(hits(reader, points, 'native', 0)):
        rules['native'] = 0
    if all(hits(reader, points, 'raw_over_48', None)):
        rules['raw_over_48'] = None
    # The ternary vector changes only when the threshold reaches an observed magnitude.
    regimes = sorted({0} | {abs(x) for h in points for x in h})
    for t in regimes:
        if all(hits(reader, points, 'threshold', t)):
            rules['threshold'] = t
            break
    row = separator.scalar(points, LABEL)
    if row is not None:
        rules['single_row'] = row
    proof, witness = separator.solve(points, LABEL)
    if proof == 'plane':
        rules['affine'] = witness
    check(row is None or 'affine' in rules, 'inconsistent affine feasibility')
    return rules, proof, witness


def tests(reader, cues, rules):
    if not rules:
        return {}
    # Parameters have already been chosen. These trials cannot affect fitted rules.
    gap = reader.trial(cues, (5, 8))
    amplitude = reader.trial(cues, (6, 7), (24, 72))
    observed = {}
    for method, rule in rules.items():
        a = hits(reader, gap, method, rule)
        b = hits(reader, amplitude, method, rule)
        observed[method] = dict(fit=True, gap_5=all(a[:8]), gap_8=all(a[8:]), both_gaps=all(a),
                                amplitude_6=all(b[:8]), amplitude_7=all(b[8:]), both_amplitudes=all(b),
                                all_tests=all(a+b))
    return observed


class Counts:
    def __init__(self):
        self.members, self.origins = Counter(), defaultdict(set)

    def add(self, seed, label, passed):
        if passed:
            self.members[label] += 1
            self.origins[label].add(seed)

    def cell(self, key):
        return dict(members=self.members[key], origins=len(self.origins[key]))

    def report(self):
        return dict(screen={k:self.cell(k) for k in SCREENS},
                    methods={m:{stage:self.cell((m, stage)) for stage in CHECKS} for m in METHODS})


def sample(reader, points, cue, seed, counts, digest):
    a, b = [distinct(h, task.TARGETS) for h in (points[:8], points[8:])]
    joint = distinct(points)
    signs = [tuple(map(src.native.sign, h)) for h in points]
    check(not distinct(signs[:8], task.TARGETS) and not distinct(signs[8:], task.TARGETS),
          'previous sign collision absent')
    for key, event in zip(SCREENS[:-1], (a, b, a and b, a and b and not joint, joint, distinct(signs)),
                          strict=True):
        counts.add(seed, key, event)
    if not joint:
        return
    rules, proof, witness = fit(reader, points)
    counts.add(seed, 'affine_impossible', proof == 'cancellation')
    success = tests(reader, task.CUES[cue], rules)
    digest.update(src.emit((seed, reader.model.uid, cue, proof, witness, rules, success)))
    for method, checks in success.items():
        for key, hit in checks.items():
            counts.add(seed, (method, key), hit)


def predictions(results):
    methods = [group['methods'] for group in results.values()]
    fitted = [m[name] for m in methods for name in ('single_row', 'affine') if m[name]['fit']['members']]
    return dict(order_new_collision=results['order']['screen']['lost_when_pooled']['members'] > 0,
                no_seven_action_pass=not any(m[k]['fit']['members'] for m in methods
                                             for k in ('native','raw_over_48','threshold')),
                affine_fit=any(m['affine']['fit']['members'] for m in methods),
                failed_transfer=any(x['all_tests']['members'] < x['fit']['members'] for x in fitted)
                                if fitted else None)


def verify(result):
    earlier.reference()
    check(src.digest((HERE/'PLAN.md').read_bytes()) == PLAN == result['plan_sha256'], 'registration drift')
    for name, body in earlier.render(False).items():
        check(body == (earlier.HERE/name).read_bytes(), 'path receipt drift')
    prior = json.loads((earlier.HERE/'results.json').read_bytes())
    check(result['classification_sha256'] == prior['classification_sha256']
          and result['assignments'] == prior['assignments'] and result['members'] == prior['members'],
          'earlier cohort drift')
    check(set(result['conditions']) == set(task.CUES)
          and result['predictions'] == predictions(result['conditions']), 'predictions or cue sets')
    for cue, block in result['conditions'].items():
        screen, methods = block['screen'], block['methods']
        check(tuple(sorted(screen)) == tuple(sorted(SCREENS)) and set(methods) == set(METHODS),
              'comparison coverage')
        for gap in (6, 7):
            check(screen[f'raw_{gap}']['members'] ==
                  prior['predictions'][cue][str(gap)]['distinct_hidden_without_threshold'],
                  'previous raw-state distinction drift')
        check(screen['raw_both_separate']['members'] ==
              screen['lost_when_pooled']['members']+screen['raw_joint']['members'], 'pooling')
        check(screen['raw_joint']['members'] == screen['affine_impossible']['members']
              + methods['affine']['fit']['members'], 'certificate coverage')
        check(not screen['sign_joint']['members'] and not methods['native']['fit']['members'],
              'native answer drift')
        for method in METHODS:
            for field in ('members', 'origins'):
                test = methods[method]
                check(all(test[k][field] <= test['fit'][field] for k in CHECKS)
                      and test['all_tests'][field] <= min(test[k][field] for k in CHECKS),
                      'transfer denominator')
    return result


def generate():
    prior = earlier.reference()
    raw = (src.DATA/'summary.json').read_bytes()
    check(src.digest(raw) == prior['roster_sha256'], 'roster reference drift')
    assignments, cases = {}, {k: Counts() for k in task.CUES}
    classes, proofs = sha256(), sha256()
    members = 0
    for seed, caps in src.roster(src.capture.panel(), json.loads(raw)['sha256'], assignments):
        for cap in caps:
            members += 1
            reader = Reader(cap)
            for name, cues in task.CUES.items():
                points = []
                for gap, states, mid, answers in reader.tapes(cues, task.GAPS):
                    f, reason, seen = earlier.s.classify(reader.model, states, mid, answers)
                    classes.update(src.emit((seed, reader.model.uid, name, gap, f, reason, seen)))
                    points.extend(v for _, v, _ in answers)
                sample(reader, points, name, seed, cases[name], proofs)
    conditions = {k:v.report() for k, v in cases.items()}
    return verify(dict(plan_sha256=PLAN, assignments=assignments, members=members,
                       classification_sha256=classes.hexdigest(), certificates_sha256=proofs.hexdigest(),
                       conditions=conditions, predictions=predictions(conditions)))


def render():
    return (json.dumps(generate(), sort_keys=True, indent=2)+'\n').encode()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true', help='reconstruct states and every certificate')
    args = cli.parse_args()
    saved = (HERE/'results.json').read_bytes()
    verify(json.loads(saved))
    if args.replay:
        check(render() == saved, 'aggregate or certificate drift')
    print('Magnitude comparisons matched.')
