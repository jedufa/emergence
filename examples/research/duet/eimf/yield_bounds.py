"""Fixed-sample Clopper–Pearson limits for independent binary origin outcomes."""
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext

from .records import integer, require


_GRID = 2**48
MAX_ASSIGNED = 50_000


def _power(x, n):
    # Positive factors throughout. Honor the caller's directed rounding
    # even for the first probability mass at the extreme of a tail.
    result = Decimal(1)
    while n:
        if n & 1:
            result *= x
        n //= 2
        if n:
            x *= x
    return result


def _certify(i, s, n, denominator, *, below):
    """Prove i/grid is below (or above) the root P(X >= s) = 1/denominator."""
    # Sum whichever side has fewer terms. For the direct tail, bound
    # P(failures <= n-s) above to prove a lower endpoint. For its complement,
    # bound P(successes <= s-1) below. Reverse for the opposite certificate.
    direct = 2*s > n
    last = n-s if direct else s-1
    base = i if direct else _GRID-i
    rounding = ROUND_CEILING if direct == below else ROUND_FLOOR
    with localcontext(Context(prec=70, rounding=rounding)):
        term = _power(Decimal(base) / _GRID, n)
        ratio = Decimal(_GRID-base) / base
        total = term
        for j in range(1, last+1):
            term = term * (n-j+1) * ratio / j
            total += term
        scaled = total * denominator
    target = 1 if direct else denominator-1
    return scaled <= target if direct == below else scaled >= target


def _lower(s, n, denominator):
    if not s:
        return 0
    lo, hi = 0, _GRID
    while hi-lo > 1:
        mid = (lo+hi)//2
        if _certify(mid, s, n, denominator, below=True):
            lo = mid
        else:
            hi = mid
    # A failed lower certificate could be caused by rounding. Independently
    # bound the opposite side within two grid steps or reject the result.
    require(lo+2 >= _GRID or _certify(lo+2, s, n, denominator, below=False),
            "binomial root bracket unresolved")
    # Leave an extra grid step for outward rounding through JSON text.
    return max(0, lo-1)


def interval(successes, assigned, missing=0, endpoints=1):
    """Enclose all completions of missing assignments. No evidence promotion."""
    integer(assigned, 1, MAX_ASSIGNED)
    integer(successes, 0, assigned)
    integer(missing, 0, assigned-successes)
    integer(endpoints, 1, 2**63-1)
    failures = assigned-successes-missing

    def limits(denominator):
        lower = _lower(successes, assigned, denominator)
        upper = _GRID - _lower(failures, assigned, denominator)
        return [lower / _GRID, upper / _GRID]

    # This one-sided pair comprises alternatives. Taking both as a single
    # confidence interval would spend the family error budget twice.
    low, high = limits(20*endpoints)
    return dict(schema="eimf.yield-bounds.v1", method="Clopper-Pearson, Bonferroni",
                assigned=assigned, successes=successes, failures=failures, missing=missing,
                endpoints=endpoints, family_alpha=0.05, interval=limits(40*endpoints),
                yield_bounds=[successes/assigned, (successes+missing)/assigned],
                one_sided_lower=low, one_sided_upper=high,
                scope="Fixed independent origins, common Bernoulli probability, equal effort. "
                      "Prespecify two-sided or a single direction. No inference for selected survivors.",
                execution_authority=False)
