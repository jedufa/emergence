"""Necessary conditions for v1. Budget exhaustion always routes to exact replay."""
from ..reversal import bounds, native, protocol as q
from ..reversal_review import observer
from .capture import check, digest, emit

STAGES = {'N': 'never_both', 'G': 'gap_impossible', 'S': 'scalar', 'I': 'interval',
          'B': 'subdivision', 'U': 'budget_unknown', 'W': 'relaxed_witness'}
REPLAY = ('U', 'W')
BUDGET = 64


def filter_model(cap, plan):
    model = native.Model(cap)
    ceiling = model.ceiling()
    if not ceiling['both']:
        return 'N', ceiling
    if not ceiling['gap_both']:
        return 'G', ceiling
    cert = bounds.scalar_certificate(model, plan)
    if cert and cert['excluded']:
        return 'S', ceiling

    cues = q.CUES[plan.family]
    forks = list(zip(q.GAP_AFTER, bounds.at_forks(model, plan), strict=True))
    for _, box in forks:
        # The two histories see the same inputs except feedback. Their
        # reachable sets both lie inside this same interval hull. Joint
        # correctness requires both opposite winners on the same cue.
        count = 0
        for cue in cues:
            end = box
            for value in cue:
                end = bounds.advance(model, end, (value, value))
            count += set(q.TASK) <= bounds.choices(model, end)
        if count < 3:
            return 'I', ceiling

    unknown = False
    for index, box in forks:
        for branch in q.HISTORIES:
            targets = [plan.target(i, index, branch) for i in range(4)]
            status = bounds.can_score(model, box, cues, targets, budget=BUDGET)['status']
            if status == 'excluded':
                return 'B', ceiling
            check(status in ('unknown', 'relaxed-witness'), 'unknown bound status')
            unknown |= status == 'unknown'
    return ('U' if unknown else 'W'), ceiling


def exact(cap, plan, stage, original, pair):
    result, inputs, truth = native.assess(plan, cap)
    strands, _, _, _, base, gain = native.p.decode(cap)
    net = observer.Controller(*strands, base, gain)
    initial = tuple(map(int, cap['factual_hidden'].split()))
    independent = observer.assess(plan.family, plan.seed, net, initial)
    expected = dict(result, schedule=vars(plan))
    check(all(emit(expected[k]) == emit(v) for k, v in independent.items()), 'review disagreement')
    ranked = int(cap['agent']) == original['uid']
    check(all(pair['branches'][b] == result['branches'][b] for b in q.HISTORIES)
          and pair['probes'] == result['probes'] and pair['screen'] == result['screen'],
          'paired and full routes disagree')
    if ranked:
        check(all(emit(original[k]) == emit(v) for k, v in expected.items()), 'ranked replay disagreement')
        check(stage in REPLAY or not result['screen'], 'false exclusion')
    branches = result['branches']
    rivals = [dict(post=points) for points in original['rivals'].values()]
    margins = q.margins(branches, rivals)
    if ranked:
        check(margins == original['margins'], 'ranked margin drift')
    joint = [r['both_correct'] for r in result['probes']]
    post = [branches[b]['post'] for b in q.HISTORIES]
    last = [branches[b]['last'] for b in q.HISTORIES]
    record = dict(uid=int(cap['agent']), stage=stage, ranked=ranked,
                  joint=joint, post=post, last=last, screen=result['screen'],
                  switches=sum(r['switches'] for r in result['probes']),
                  reader_sha256=digest(emit(independent)), input_sha256=digest(inputs),
                  trace_sha256=digest(truth), updates=result['updates'])
    if result['screen']:
        record.update(margins=margins, capture=cap, probes=result['probes'], branches=branches)
    return record, inputs, truth


def rank_key(r, draws):
    return (-min(r['joint']), -sum(r['joint']), -min(map(min, r['post'])),
            -min(map(min, r['last'])), draws[r['uid']], r['uid'])
