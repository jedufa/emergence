"""Recount the full archived roster on the balanced detached cue test."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from ..reversal import native
from ..reversal.census import check, digest, emit
from ..reversal_review.observer import Controller
from ..rosters import capture, records
from . import protocol as task

HERE = Path(__file__).resolve().parent
DATA = capture.HERE/'data'
ROSTER_SHA256 = 'd5ec11ba143073d070ca0c6f455e337d848bd847e9103b2bd4df572342626a0b'


def pages(family, hashes):
    count = capture.EXPECTED[family][0]
    for start in range(0, count, 16):
        name = f'{family}-{start//16 + 1}.jsonl'
        raw = (DATA/name).read_bytes()
        check(digest(raw) == hashes[name], 'roster page changed')
        lines = raw.splitlines()
        check(len(lines) == min(count-start, 16), 'page coverage')
        yield from map(json.loads, lines)


def roster(panel, hashes, assignments):
    for family, (populated, size) in capture.EXPECTED.items():
        snapshots = pages(family, hashes)
        totals = Counter(assigned=0, tested=0, lost=0, ineligible=0, eligible=0)
        for label, row, prior in panel.values():
            if label != family:
                continue
            totals['assigned'] += 1
            totals[prior['status']] += 1
            if row['roster']:
                # Checks UID, slot and age order, digest of all captures, frame
                # references, ranked identity and each actual state and action.
                caps = records.unpack(next(snapshots), row)
                totals['eligible'] += len(caps)
                yield row['seed'], caps
        check(next(snapshots, None) is None and totals == dict(
            assigned=256, tested=populated, lost=256-populated, ineligible=0, eligible=size),
              'origin or individual count drift')
        assignments[family] = dict(totals)


def readers(cap):
    model = native.Model(cap)
    strands, width, prefix, last, base, gain = native.p.decode(cap)
    check(gain == 96 and 0 <= width <= 6 and len(prefix) == len(model.initial) == width
          and len(last) == 7 and len(base) == 7 and all(abs(v) < 2**30 for v in base)
          and all(abs(v) <= 1023 for v in (*model.initial, *prefix, *last)), 'snapshot bounds')
    # The second reader decodes packets by row length rather than absolute offsets.
    other = Controller(*strands, base, gain)
    check(advance(model, tuple(prefix), last) == model.initial, 'history reconstruction')
    return model, other


def advance(model, state, sequence):
    for value in sequence:
        state = model.step(state, value, False)
    return state


def query(model, state, cue):
    final = advance(model, state, cue)
    scores = model.score(final)
    return native.winner(scores), final, scores


def verify_query(other, state, cue, result):
    winner, final, scores = other.choose(other.advance(state, cue))
    check((winner, final, tuple(scores)) == result, 'query arithmetic drift')


def replay(model, other, cues, gap):
    """Both gaps start afresh. Each question forks from the same pre-query state."""
    ordinary, erased = [], []
    for first, low_first in task.HISTORIES:
        sequence = task.history(cues, first, low_first, gap)
        state = advance(model, model.initial, sequence)
        observed = other.advance(model.initial, sequence)
        check(state == observed, 'history arithmetic drift')
        for cue in cues:
            result = query(model, state, cue)
            sham = query(model, tuple(list(state)), cue)
            reset = query(model, (0,) * model.n, cue)
            check(sham == result, 'copy changed a decision')
            verify_query(other, observed, cue, result)
            verify_query(other, other.zero, cue, reset)
            ordinary.append(result)
            erased.append(reset)
    check(erased == erased[:2] * 4, 'reset retained history')
    return ordinary, erased


def measure(results):
    winners = [row[0] for row in results]
    unique = [scores.count(scores[w]) == 1 for w, _, scores in results]
    return task.measure(winners, unique)


class Totals:
    """Track origin incidence after evaluating both gaps on the same member."""

    def __init__(self):
        self.members = Counter()
        self.origins = Counter()
        self.last = {}
        self.answers = Counter()
        self.hist = [0]*9
        self.unique_hist = [0]*9

    def add(self, seed, flags, counts=None):
        for k, flag in flags.items():
            self.members[k] += int(flag)
            if flag and self.last.get(k) != seed:
                self.origins[k] += 1
                self.last[k] = seed
        if counts is not None:
            self.hist[counts['correct']] += 1
            self.unique_hist[counts['unique_correct']] += 1
            self.answers.update(counts)

    def report(self, size):
        out = dict(members=dict(self.members), origins={k:self.origins[k] for k in self.members})
        if self.answers:
            check(sum(self.hist) == sum(self.unique_hist) == size
                  and sum(self.hist[5:]) == self.members['above_four']
                  and self.hist[8] == self.members['complete']
                  and self.unique_hist[8] == self.members['strict'], 'histogram drift')
            out.update(counts=dict(self.answers), histogram=self.hist,
                       unique_correct_histogram=self.unique_hist,
                       maximum=max(i for i, n in enumerate(self.hist) if n))
        return out


def generate():
    raw = (DATA/'summary.json').read_bytes()
    check(digest(raw) == ROSTER_SHA256, 'archived summary changed')
    hashes = json.loads(raw)['sha256']
    controls = task.controls()
    assignments, trace = {}, sha256()
    tables = {name: {key: Totals() for key in ('6', '7', 'either_gap', 'both_gaps', 'reset')}
              for name in task.CUES}
    members, queries = 0, 0
    for seed, caps in roster(capture.panel(), hashes, assignments):
        for cap in caps:
            model, other = readers(cap)
            members += 1
            for name, cues in task.CUES.items():
                table = tables[name]
                flags, reference = [], None
                for gap in task.GAPS:
                    answers, erased = replay(model, other, cues, gap)
                    queries += len(answers)
                    trace.update(emit((seed, model.uid, name, gap, answers, erased)))
                    if reference is None:
                        reference = erased
                    check(erased == reference, 'reset depended on gap')
                    counts, hit = measure(answers)
                    table[str(gap)].add(seed, hit, counts)
                    flags.append(hit)
                counts, reset = measure(reference)
                check(not reset['changed'] and counts['correct'] <= 4, 'incorrect reset')
                table['reset'].add(seed, reset, counts)
                for key, op in (('either_gap', any), ('both_gaps', all)):
                    table[key].add(seed, {k: op(f[k] for f in flags) for k in flags[0]})
    check(members == 34215 and queries == members * 32, 'incomplete replay')
    conditions = {name: {k: v.report(members) for k, v in table.items()}
                  for name, table in tables.items()}
    return dict(protocol='duet.association.v1', assignments=assignments, members=members,
                conditions=conditions, controls=controls, ordinary_queries=queries,
                sham_queries_matched=queries, reset_queries=queries,
                two_reader_queries_matched=2*queries, answers_sha256=trace.hexdigest(),
                plan_sha256=digest((HERE/'PLAN.md').read_bytes()), roster_sha256=ROSTER_SHA256)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', type=Path, help='write an aggregate receipt to a fresh path')
    args = cli.parse_args()
    result = generate()
    payload = (json.dumps(result, indent=2, sort_keys=True) + '\n').encode()
    if args.record:
        with args.record.open('xb') as out:
            out.write(payload)
    else:
        check(payload == (HERE/'results.json').read_bytes(), 'aggregate replay drift')
    print(result['members'], 'controllers,', result['ordinary_queries'], 'answers,',
          result['answers_sha256'])
