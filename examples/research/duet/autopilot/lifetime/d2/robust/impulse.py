"""Exploratory one-reading tolerance. Keep target labels fixed when a scalar changes."""
import argparse
from itertools import product
import json

from . import probe as p


def coef(lag):
    """Signed change in each final value for a +1 impulse lag updates earlier."""
    p.check(type(lag) is int and 0 <= lag <= 15, 'bad lag')
    u = (-1)**lag
    delay = -u if lag else 0
    j, k = lag//2, (lag-1)//2
    return u, lag%2, u*(1+j), u*(1-j), delay*(2+k), delay*(2-k)


def eligible(a, d, radius, gap_only):
    return p.domain(a,d) and (gap_only or d+radius <= 47)


def guaranteed(a, d, radius, gap_only):
    p.check(eligible(a,d,radius,gap_only) and 1 <= radius <= (5 if gap_only else 3),
            'outside disturbance range')
    k, m = (5,2) if gap_only else (8,5)
    return 2*a-48 >= radius and 2*(d-a) > k*radius and 240-6*a-2*d >= m*radius


def apply(state, delta, lag):
    return tuple(x+delta*k for x,k in zip(state,coef(lag),strict=True))


def check_all(replay=False):
    """Cross every eligible pulse, including amplitudes predicted to fail."""
    net = p.design('both')
    counts = {}
    total = 0
    for gap_only, stop in ((False,3),(True,5)):
        for radius in range(1,stop+1):
            pairs = [(a,d) for a,d in p.GRID if eligible(a,d,radius,gap_only)]
            found = []
            for a,d in pairs:
                passed = True
                for g, (s,h,q) in product(p.GAPS, p.AXES):
                    tape = p.ordered(a,d,g,s,h,q)
                    final = p.final('both',a,d,g,s,h,q)
                    lags = range(2,2+g) if gap_only else range(len(tape))
                    states = [p.ZERO]
                    if replay:
                        for x in tape:
                            states.append(net.step(states[-1], x))
                        p.check(states[-1] == final, 'ordinary update')
                    for lag, delta in product(lags, (-radius,radius)):
                        shifted = apply(final, delta, lag)
                        if replay:
                            j = len(tape)-1-lag
                            last = net.step(states[j], tape[j]+delta)
                            for x in tape[j+1:]:
                                last = net.step(last, x)
                            p.check(shifted == last, 'impulse disagreement')
                        passed &= s*h*q*net.signed(shifted) > 0
                        total += 1
                p.check(passed == guaranteed(a,d,radius,gap_only), 'wrong boundary')
                if passed:
                    found.append((a,d))
            # The search tests each magnitude separately. Smaller magnitudes
            # have larger domains and have already passed on every retained pair.
            key = 'gap' if gap_only else 'all'
            if radius > 1:
                p.check(set(found) <= previous, 'non-nested pass set')
            previous = set(found)
            counts.setdefault(key, []).append(dict(radius=radius, eligible=len(pairs),
                                                    pass_count=len(found), by_cue=p.runs(found)))
    return dict(counts=counts, perturbed_questions=total)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true', help='also step every perturbed suffix')
    result = check_all(cli.parse_args().replay)
    print(json.dumps(result, indent=2))
