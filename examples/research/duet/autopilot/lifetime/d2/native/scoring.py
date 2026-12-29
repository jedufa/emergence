"""Reconstruct paired choices using integer policy, sensory and motor terms."""
from .replay import check, e

SCENTS = (-16, 16)


def effective(d):
    features = d['features'].copy()
    # Native upkeep charges a fee but cancels its effect on the input bin.
    features[1] = e.clip(d['before']//8-16)
    return features


def winner(scores):
    return scores.index(max(scores))


def policy(archive, person):
    strands, width, _, _, _, gain = e.late.p.decode(archive['capture'])
    check(width == person['width'] and gain == 96, 'controller dimensions')
    offset = e.late.p.OFFSETS
    genes = [sum(side[i] for side in strands if i < len(side)) for i in range(offset[width])]
    motors = [genes[k+2:k+9] for k in offset[:width]]
    weights = [person['policy'][j:j+16] for j in range(0, 112, 16)]
    return weights, motors, genes


def votes(motors, hidden):
    signs = [e.sign(x) for x in hidden]
    check(len(signs) == len(motors), 'wrong state length')
    return [96*sum(s*row[k] for s, row in zip(signs, motors)) for k in range(7)]


def readout(weights, motors, factual, other):
    """Return pairs of seven scores for factual, private-only and energy-only swaps."""
    f, g = effective(factual), effective(other)
    check(f[8] == g[8] and f[8] in SCENTS, 'unmatched current cues')
    actual = SCENTS.index(f[8])
    f[8] = 0
    base = [sum(a*b for a, b in zip(row, f, strict=True)) for row in weights]
    m, n = (votes(motors, state['hidden']) for state in (factual, other))

    def endpoints(memory, energy_delta):
        fixed = [u+v+energy_delta*w[1] for u, v, w in zip(base, memory, weights, strict=True)]
        return tuple(tuple(b+x*w[8] for b, w in zip(fixed, weights)) for x in SCENTS)

    original = endpoints(m, 0)
    private = endpoints(n, 0)
    energy = endpoints(m, g[1]-f[1])
    check(list(original[actual]) == factual['scores'] and
          winner(original[actual]) == factual['action'], 'factual corner')
    # Independent route from the donor's *observed* scores. Remove only
    # differences in current inputs. This calculation never reads memory.
    differences = [(k, u-v) for k, (u, v) in enumerate(zip(f, g, strict=True)) if u != v]
    restored = [b+sum(row[k]*delta for k, delta in differences)
                for b, row in zip(other['scores'], weights, strict=True)]
    for x, held, swapped, billed in zip(SCENTS, original, private, energy, strict=True):
        check(all(swapped[j] == restored[j]+x*w[8]
                  and billed[j] == held[j]+(g[1]-f[1])*w[1] for j, w in enumerate(weights)),
              'transplanted score mismatch')
    g[8] = 0
    if f == g:
        check(list(private[actual]) == other['scores'], 'matched donor corner')
    if f[1] == g[1]:
        check(original == energy, 'changed scores at fixed energy bin')
    if m == n:
        check(original == private, 'changed scores at fixed motor vote')
    return original, private, energy


def compare(counts, left, right, weights, observed, matched):
    """One rectangle. Keep categorical codes separate from binary preferences."""
    slopes = [w[8] for w in weights]
    winners, choices, effects = [], [], []
    for low, high in (left, right):
        effects.append([b-a for a, b in zip(low, high, strict=True)])
        a, b = winner(low), winner(high)
        check(a == b or slopes[a] < slopes[b], 'winner slope ordering')
        winners.append((a, b))
        choices.append((low[5] > low[0], high[5] > high[0]))
        for scores in (low, high):
            counts['corners'] += 1
            counts['max_ties'] += scores.count(max(scores)) > 1
            counts['pair_ties'] += scores[5] == scores[0]
            counts['other_wins'] += winner(scores) not in (0, 5)
    counts['mixed_difference'] += effects[0] != effects[1]
    check(effects[0] == effects[1] == [32*w for w in slopes], 'scent coefficient drift')

    def reverses(p, q):
        return p[0] != p[1] and p == q[::-1]

    x, y = winners
    counts['winner_reversals'] += reverses(x, y)
    counts['preference_reversals'] += reverses(*choices)
    check(not reverses(x, y) and not reverses(*choices), 'reversed preference')
    gather = [(a == 5, b == 5) for a, b in winners]
    counts['gather_other_reversals'] += reverses(*gather)
    counts['preference_changed'] += choices[0] != choices[1]
    counts['rest_gather_changed'] += any({a, b} == {0, 5} for a, b in zip(x, y))
    counts['cue_response_changed'] += (x[0] != x[1]) != (y[0] != y[1])
    counts['factual_cue_changed'] += x[observed] != y[observed]
    counts['changed_endpoints'] += sum(a != b for a, b in zip(x, y))
    counts['changed_contexts'] += x != y
    counts['strict_changed'] += any(
        u != v and p.count(max(p)) == q.count(max(q)) == 1
        for u, v, p, q in zip(x, y, left, right, strict=True))
    counts['matched_bin_changed'] += matched and x != y
    return x != y


def physical(counts, traces, genes):
    """Count exposure, actual feedback and saturation before any crossing."""
    for steps in traces.values():
        for d in steps:
            h = d['hidden']
            counts['choices'] += 1
            counts['neutral' if not d['cue'] else 'signed'] += 1
            counts['bound_at_choice'] += any(abs(x) == 1023 for x in h)
            counts['fee_bin_corrected'] += effective(d)[1] != d['features'][1]
            counts['energy_at_bound'] += abs(effective(d)[1]) == 127
            counts['terminal'] += not d['alive']
            counts['terminal_gathers'] += not d['alive'] and d['action'] == 5
            counts['surviving_gathers'] += bool(d['alive'] and d['action'] == 5)
            if not d['alive']:
                continue
            unbounded = []
            for i, start in enumerate(e.late.p.OFFSETS[:len(h)]):
                subtotal = sum(e.sign(genes[start+9+2*j])*h[j] for j in range(i+1))
                unbounded.append(subtotal+e.sign(genes[start])*d['after'])
            check(d['updated'] == [max(-1023, min(1023, x)) for x in unbounded], 'state update')
            counts['clipped_updates'] += any(abs(x) > 1023 for x in unbounded)
    left, right = traces[-1, 'switch'], traces[1, 'switch']
    first = e.common_prefix(left, right)
    length = first+1 if first is not None else len(left)
    counts['pre_feedback_pairs'] += length
    for p, q in zip(left[:length], right[:length], strict=True):
        check(p['good'] != q['good'] and p['cue'] == q['cue'] and p['scores'] == q['scores']
              and p['features'] == q['features'] and p['hidden'] == q['hidden'], 'outcome leakage')
    if first is not None:
        counts['first_unequal_intake'] += 1
        p, q = left[first], right[first]
        check(p['action'] == q['action'] == 5 and p['intake'] == -q['intake'], 'feedback source')
        counts['both_survive'] += p['alive'] and q['alive']
        if p['alive'] and q['alive']:
            counts['update_changed'] += p['updated'] != q['updated']
            counts['sign_changed'] += any(e.sign(a) != e.sign(b)
                                          for a, b in zip(p['updated'], q['updated'], strict=True))
