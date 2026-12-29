# Binary yield per assigned origin

The [yield reader](yield_bounds.py) implements the binary endpoint in
[EIMF §6](../../../../docs/research/Emergence_EIMF_Design_v1.md#6-statistics-and-automated-decisions).
It takes counts only. No campaign or archive is loaded, and the result
carries no evidence status.

From the repository root, an illustrative calculation is

```sh
python3 -BS -m examples.research.duet.eimf yield-bounds --successes 0 --assigned 100
```

In Python use `yield_bounds.interval(successes, assigned, missing=0, endpoints=1)`.
The default two-sided 95% upper endpoint for zero successes in 100 trials
is about 3.62%. If the upper direction alone was prespecified, the one-sided
95% bound is about 2.95%. Both values follow from `1 − tail_probability^(1/100)`.

## What belongs in the denominator

Register the sampling design, fixed sample size, success criterion, search
effort, direction and endpoint family before collecting results. Each
independently sampled origin contributes one binary outcome. For example,
count an origin once if any individual meets the criterion under the
specified search budget. Natural extinction gives zero yield. Count an
unresolved assignment such as an execution failure in both `assigned` and
`missing`. All counts are integers and `successes + missing ≤ assigned`.

This model assumes a common success probability. It cannot verify the
sampling design or independence. Never count descendants, repeated schedules
or CPU/GPU replays as new origins. The historical 126 entrants are a
selected cohort. Their size alone cannot justify this model. Use the
[paired contrast reducer](EVIDENCE.md) for paired differences.

## Reading the result

* `yield_bounds` displays the sample fractions s/n and (s+u)/n for s known
  successes, u unresolved assignments and n assigned origins. The integer
  counts preserve the exact ratios. These describe the possible completions.
* `interval` encloses the two-sided Clopper–Pearson intervals for **all**
  completions. Its lower endpoint treats every unresolved assignment as
  a failure. The upper endpoint treats every one as a success. With m
  prespecified endpoints the Bonferroni tail probability is 1/(40m).
  All missing gives [0, 1].
* `one_sided_lower` and `one_sided_upper` each use 1/(20m). Choose a single
  direction in advance if using these. Taking both together spends twice the
  intended family error budget. Repeated looks also require a separate plan.

The lower limit for s > 0 solves `P(X ≥ s) = tail_probability` for
`X ~ Binomial(n, p)`. Its value at s = 0 is zero. Symmetry gives the upper
limit from the observed failure count. The algorithm sums the shorter
binomial tail using positive terms and directed 70-digit decimal arithmetic.
It bisects a grid of spacing 2⁻⁴⁸, checks the opposite side of the bracket,
then allows one extra outward grid step for JSON serialization. This uses
the exact binomial model with conservative numerical endpoints. The reader
accepts 1 to 50,000 assignments to bound the number of terms and stay within
decimal exponent limits. It uses constant auxiliary space.
