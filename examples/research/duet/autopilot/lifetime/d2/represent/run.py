"""Replay synthetic positive controls on the detached native scalar reader."""
import argparse
import json
from pathlib import Path

from ...association import protocol as task
from ...reversal import native
from ...reversal.census import check, digest
from ...reversal_review.observer import Controller
from .circuit import SHORT, ORDER, LEVEL, SEED, TIES

HERE = Path(__file__).resolve().parent
ZERO = (0,) * 7
GAIN = 96


def question(family, gap, first, low_first, query):
    if family == 'short':
        return (48, (24,72)[first], (84,12)[low_first]), ((24,72)[query],)
    cues = task.CUES[family]
    return task.history(cues, first, low_first, gap), cues[query]


class Audit:
    def __init__(self):
        self.payload = []
        self.truth = []

    def advance(self, net, old, stream, diagonal=True):
        strands = net.strands()
        n = len(net.rows)
        packet = Controller(*strands, ZERO, GAIN)
        check(1 <= len(stream) <= 242, 'stream length')
        fields = n, 0, GAIN, int(diagonal), len(stream), *strands[0], *old, *ZERO, *stream
        self.payload.append(' '.join(map(str, fields)))
        for x in stream:
            other = packet.advance(old, (x,), diagonal)
            old = net.step(old, x, diagonal)
            vote = GAIN * net.signed(old)
            scores = [-vote, 0, 0, 0, 0, vote, 0]
            winner = scores.index(max(scores))
            check(packet.choose(other) == (winner, old, scores), 'packet disagreement')
            self.truth.append(','.join(map(str, (x, *old, *scores, winner))))
        return old

    def answers(self, net, family, gap, condition='normal', shift=0, pad=0):
        out = []
        zero = (0,) * len(net.rows)
        enabled = condition != 'ablated'
        for first, low, query in task.QUESTIONS:
            history, cue = question(family, gap, first, low, query)
            if shift:
                check(family != 'short', 'feedback addresses')
                history = list(history)
                for i in (2, 6):
                    history[i] += shift if history[i] > 48 else -shift
                history = tuple(history)
            history = (48,) * pad + history
            if condition in ('reset', 'sham'):
                old = self.advance(net, zero, history)
                restore = zero if condition == 'reset' else tuple(list(old))
                last = self.advance(net, restore, cue)
            else:
                last = self.advance(net, zero, history + cue, enabled)
            out.append(net.signed(last))
        return out

    def streams(self):
        return tuple(('\n'.join(x)+'\n').encode() for x in (self.payload, self.truth))


def hits(votes):
    check(len(votes) == 8, 'incomplete comparison')
    return sum(v > 0 if y == 5 else v < 0 for v, y in zip(votes, task.TARGETS, strict=True))


def evaluate(native_check=False):
    audit = Audit()
    record = {}
    for net, family, name in [(SHORT,'short','short'), (SEED,'order','seed'), (LEVEL,'level','level'),
                              (ORDER,'order','order'), (TIES,'order','ties')]:
        left, right = net.strands()
        item = dict(width=len(net.rows), left=list(left), right=list(right),
                    unit_edits=sum(abs(v) for v in left), gaps={})
        for g in ((0,) if family == 'short' else task.GAPS):
            normal = audit.answers(net, family, g)
            check(audit.answers(net, family, g, 'sham') == normal, 'sham changed answer')
            reset = audit.answers(net, family, g, 'reset')
            ablated = audit.answers(net, family, g, 'ablated')
            check(reset == reset[:2]*4 and hits(reset) <= 4, 'reset retained information')
            if family != 'short':
                check(ablated == ablated[:2]*4 and hits(ablated) <= 4, 'acyclic recall')
            item['gaps'][str(g)] = dict(votes=normal, unique_correct=hits(normal),
                                        reset_votes=reset, ablated_votes=ablated)
        record[name] = item
    for name, expect in [('short',[8]), ('seed',[2,8]), ('level',[8,5]), ('order',[8,8]), ('ties',[0,0])]:
        check([row['unique_correct'] for row in record[name]['gaps'].values()] == expect,
              'unexpected performance')
    # Exploratory timing, scale and cross-family controls on the finished design.
    sensitivity = dict(gaps_0_to_45=[hits(audit.answers(ORDER, 'order', g)) for g in range(46)])
    for name, family, params in [('level','level',{}), ('one_neutral_before','order',dict(pad=1)),
                                 ('feedback_13_83','order',dict(shift=-1)),
                                 ('feedback_11_85','order',dict(shift=1))]:
        sensitivity[name] = [hits(audit.answers(ORDER, family, g, **params)) for g in task.GAPS]
    inputs, expected = audit.streams()
    if native_check:
        native.verify(inputs, expected)
    return dict(controls=record, sensitivity=sensitivity, plan_sha256=digest((HERE/'PLAN.md').read_bytes()),
                updates=len(audit.truth), segments=len(audit.payload), input_sha256=digest(inputs),
                output_sha256=digest(expected))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--native', action='store_true', help='also compile and replay both native readers')
    cli.add_argument('--record', type=Path, help='save to a new path only')
    args = cli.parse_args()
    result = evaluate(args.native)
    body = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(body)
    else:
        check(body == (HERE/'results.json').read_bytes(), 'different results')
    print(result['updates'], 'verified updates', 'including both native builds' if args.native else '')
