"""Two failure orders. Each comparison is within one controller, cue set and gap."""
from itertools import product

from ...association import protocol as task
from ...reversal.native import sign

# History index 2*first_cue + low_first. Query index 2*history + queried_cue.
CUE = ((0, 2), (1, 3))
OUTCOME = ((0, 1), (2, 3))
SWAPS = tuple((2*i+q, 2*j+q) for (i, j), q in product(OUTCOME, (0, 1)))
FIXED_QUERY = tuple((2*i+q, 2*j+q) for (i, j), q in product(CUE+OUTCOME, (0, 1)))
POS = tuple(i for i, t in enumerate(task.TARGETS) if t == 5)
NEG = tuple(i for i, t in enumerate(task.TARGETS) if t == 0)
OPPOSED = tuple(product(POS, NEG))
STAGES = ('sensor', 'after_outcomes', 'after_gap', 'after_query', 'signs', 'relative_votes',
          'winner', 'strict_change', 'strict_pair', 'both_directions', 'complete')
DIRECTIONS = ('strict_to_rest', 'strict_to_gather')


def hidden_failures(gap):
    return ('no_sensor', 'cue_6', 'cue_7', 'outcome_7', 'both_7',
            *(f'neutral_{i}' for i in range(1, gap+1)), 'query_1', 'query_2')


def full_categories(gap):
    return hidden_failures(gap) + ('signs', 'relative_votes', 'inseparable', 'offset_loss',
                                   'offset_tie', 'competitor_loss', 'competitor_tie', 'pass')


def visible(values, pairs):
    return sum(values[i] != values[j] for i, j in pairs)


def observations(states):
    """states[t] holds the four complete private vectors after t shared-clock updates."""
    return dict(cue_2=visible(states[2], CUE), cue_6=visible(states[6], CUE),
                cue_7=visible(states[7], CUE), outcome_3=visible(states[3], OUTCOME),
                outcome_7=visible(states[7], OUTCOME), cue_gap=visible(states[-1], CUE),
                outcome_gap=visible(states[-1], OUTCOME))


def votes(scores, base):
    """Private contributions to six score differences against rest."""
    return tuple((s-scores[0])-(b-base[0]) for s, b in zip(scores[1:], base[1:], strict=True))


def evidence(sensor, states, final, signs, contrasts, scores, winners):
    """Every surviving contrast must be the same comparison at successive stages."""
    unique = tuple(s.count(s[a]) == 1 for s, a in zip(scores, winners, strict=True))
    strict = [(i, j) for i, j in SWAPS if unique[i] and unique[j] and winners[i] != winners[j]]
    correct = [(i, j) for i, j in strict
               if winners[i] == task.TARGETS[i] and winners[j] == task.TARGETS[j]]
    directions = {winners[j] for _, j in correct}
    reached = (sensor, bool(visible(states[7], OUTCOME)), bool(visible(states[-1], OUTCOME)),
               bool(visible(final, SWAPS)), bool(visible(signs, SWAPS)),
               bool(visible(contrasts, SWAPS)), bool(visible(winners, SWAPS)),
               bool(strict), bool(correct), len(directions) == 2, len(correct) == 4)
    task.check(all(a or not b for a, b in zip(reached, reached[1:])), 'non-nested outcome evidence')
    return dict(zip(STAGES+DIRECTIONS, (*reached, 0 in directions, 5 in directions), strict=True))


def failure(flags):
    return next((k for k in STAGES if not flags[k]), 'pass')


def threshold(contrasts, scores):
    # Index 4 of the six differences is action 5 against action 0.
    if min(contrasts[i][4] for i in POS) <= max(contrasts[j][4] for j in NEG):
        return 'inseparable'
    for name, opponents in [('offset', lambda target: (5-target,)),
                            ('competitor', lambda target: (1, 2, 3, 4, 6))]:
        smallest = min(s[t] - max(s[k] for k in opponents(t))
                       for s, t in zip(scores, task.TARGETS, strict=True))
        if smallest <= 0:
            return name+('_tie' if smallest == 0 else '_loss')
    return 'pass'


def collision(values, pairs):
    return any(values[i] == values[j] for i, j in pairs)


def full(sensor, states, query_one, final, signs, contrasts, scores):
    """Compare only histories with identical remaining inputs and opposite requirements."""
    if not sensor:
        return 'no_sensor'
    if collision(states[6], CUE):
        return 'cue_6'
    cue, outcome = (collision(states[7], pairs) for pairs in (CUE, OUTCOME))
    if cue or outcome:
        return 'both_7' if cue and outcome else 'cue_7' if cue else 'outcome_7'
    for i, values in enumerate(states[8:], 1):
        if collision(values, CUE+OUTCOME):
            return f'neutral_{i}'
    if collision(query_one, FIXED_QUERY):
        return 'query_1'
    for name, values in (('query_2', final), ('signs', signs), ('relative_votes', contrasts)):
        if collision(values, OPPOSED):
            return name
    return threshold(contrasts, scores)


def classify(model, states, query_one, answers):
    winners, final, scores = zip(*answers, strict=True)
    signs = [tuple(map(sign, state)) for state in final]
    contrasts = [votes(s, model.base) for s in scores]
    sensor = any(model.sense)
    flags = evidence(sensor, states, final, signs, contrasts, scores, winners)
    reason = full(sensor, states, query_one, final, signs, contrasts, scores)
    task.check(flags['complete'] == (reason == 'pass'), 'strict pass drift')
    task.check(collision(final, OPPOSED) == (reason in hidden_failures(len(states)-8)),
               'terminal collision inconsistent with earlier merge')
    return flags, reason, observations(states)
