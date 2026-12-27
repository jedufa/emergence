"""One-birth arithmetic for the ranked two-unit study. No simulation."""
from fractions import Fraction


def probability(rate):
    # Both inherited alleles are zero. Sum the two independent point edits.
    masses = {0: 1 - rate, -1: rate / 2, 1: rate / 2}
    counts = {i: Fraction(0) for i in range(-2, 3)}
    for a, pa in masses.items():
        for b, pb in masses.items():
            counts[a + b] += pa * pb
    assert sum(counts.values()) == 1
    nonzero = 1 - counts[0]
    unequal_ranks = 1 - sum(x**2 for x in counts.values())
    unequal_outputs = 1 - sum(x**7 for x in counts.values())
    # Unequal ranks select exactly one possible direction. Its weight
    # and both inputs must be nonzero, and half the sign triples oppose.
    delta = unequal_ranks * nonzero**3 / 2
    return delta, delta * unequal_outputs


if __name__ == "__main__":
    assert probability(Fraction(0)) == (0, 0)
    comparison, varied = probability(Fraction(8, 1024))
    print("Conditional probabilities from a blank diploid pair")
    print(f"Comparison before clipping  {float(comparison):.8g}")
    print(f"Also varies motor weights   {float(varied):.8g}")
