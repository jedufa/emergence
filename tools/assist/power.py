"""Hypothetical sensitivity for a paired, multiplicity-adjusted exact sign test."""
import math


def cutoffs(limit, family):
    """Largest minority sign count allowed at each number of non-ties (-1 if none)."""
    k, tail, boundary = -1, 0, 0
    result = [k]
    for d in range(1, limit+1):
        # Pascal's rule: T(d,k) = 2*T(d-1,k) - C(d-1,k). Adding a sign
        # leaves the cutoff fixed or raises it by one. Test the latter first.
        tail = 2*tail - boundary
        candidate = 1 if k < 0 else boundary*d//(k+1)
        if 40*family*(tail+candidate) < 1 << d:
            k += 1
            tail += candidate
            boundary = candidate
        elif k >= 0:
            boundary = boundary*d//(d-k)
        result.append(k)
    return result


def lower(n, k, p, q):
    """Binomial CDF. Sum the smaller tail relative to its boundary mass."""
    if k >= n:
        return 1.0
    if k < 0 or q == 0:
        return 0.0
    if p == 0:
        return 1.0
    if k > n*p:
        return 1 - lower(n, n-k-1, q, p)
    log_mass = math.fsum((math.lgamma(n+1), -math.lgamma(k+1), -math.lgamma(n-k+1),
                          k*math.log(p), (n-k)*math.log(q)))
    weight = total = 1.0
    for j in range(k, 0, -1):
        weight *= j*q / ((n-j+1)*p)
        if total+weight == total:
            break
        total += weight
    return math.exp(log_mass + math.log(total))


def exposure(n, rate):
    """Relative probabilities of non-tie counts. Anchor at the mode to avoid underflow."""
    mode = min(n, int((n+1)*rate))
    yield mode, 1.0
    if 0 < rate < 1:
        weight = 1.0
        for j in range(mode, 0, -1):
            weight *= j*(1-rate) / ((n-j+1)*rate)
            if not weight:
                break
            yield j-1, weight
        weight = 1.0
        for j in range(mode, n):
            weight *= (n-j)*rate / ((j+1)*(1-rate))
            if not weight:
                break
            yield j+1, weight


def sensitivity(assigned, non_tie_rate, positive_share, family=6, predicted_positive=False, given=None):
    """One hypothetical alternative across a preselected sample grid."""
    if not assigned or any(type(n) is not int or not 1 <= n <= 32768 for n in assigned):
        raise ValueError("use 1..32768 assigned origins per design")
    if type(family) is not int or family < 1 or type(predicted_positive) is not bool:
        raise ValueError("expected positive family size and boolean direction flag")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in (non_tie_rate, positive_share)):
        raise ValueError("rates must be probabilities in [0,1]")
    sizes = sorted(set(assigned))
    if given is None:
        given = [math.floor(n*non_tie_rate+0.5) for n in sizes]
    if any(type(d) is not int or not 0 <= d <= sizes[-1] for d in given):
        raise ValueError("fixed non-ties must be between zero and the largest assignment")
    minimum = (40*family).bit_length()
    cuts = cutoffs(sizes[-1], family)
    powers = {}

    def conditional(d):
        if d not in powers:
            k, p = cuts[d], positive_share
            probability = lower(d, k, 1-p, p)
            if not predicted_positive:
                probability += lower(d, k, p, 1-p)
            powers[d] = min(1.0, probability)
        return powers[d]

    grid = []
    for n in sizes:
        terms = list(exposure(n, non_tie_rate))
        norm = math.fsum(w for d, w in terms)
        marginal = math.fsum(w*conditional(d) for d, w in terms)/norm
        possible = math.fsum(w for d, w in terms if d >= minimum)/norm
        grid.append(dict(assigned=n, expected_non_ties=float(format(n*non_tie_rate, ".15g")),
                         probability_enough_non_ties=possible, unconditional_power=marginal))
    fixed = [dict(non_ties=d, minimum_positive=d-cuts[d] if cuts[d] >= 0 else None,
                  conditional_power=conditional(d)) for d in sorted(set(given))]
    return dict(non_tie_rate=non_tie_rate, positive_share=positive_share, family=family,
                predicted_positive=predicted_positive, minimum_non_ties=minimum,
                conditional=fixed, grid=grid, target=0.9,
                first_grid_at_target=next((r["assigned"] for r in grid if r["unconditional_power"] >= 0.9), None),
                scope="Hypothetical per-comparison power, independent origins and common rates. "
                      "Ties stay assigned. Two-sided exact sign test, Bonferroni adjusted p < 0.05. "
                      "Sign balance need not imply zero mean. Joint power across correlated tests is unknown.")


def register(subparsers):
    p = subparsers.add_parser("power", help="plan a paired sign test under hypothetical probabilities")
    p.add_argument("--assigned", type=int, nargs="+", default=[96], metavar="N", help="assigned origins, default 96")
    p.add_argument("--non-tie-rate", type=float, required=True, help="probability an origin has a nonzero contrast")
    p.add_argument("--positive-share", type=float, required=True, help="positive fraction among non-ties")
    p.add_argument("--family", type=int, default=6, help="Bonferroni test count, default 6")
    p.add_argument("--predicted-positive", action="store_true", help="also require more positive signs than negative")
    p.add_argument("--given", type=int, nargs="+", metavar="D", help="fixed non-tie counts, default nearest expectations")
    p.set_defaults(handler=lambda a: sensitivity(a.assigned, a.non_tie_rate, a.positive_share, a.family,
                                               a.predicted_positive, a.given))
