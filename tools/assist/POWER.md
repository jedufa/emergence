# Plan a matched sign test

Use this offline calculator for **hypothetical designs** before opening
outcomes. It reads no study data, draws no samples and starts no simulation.
The [D3-C roadmap](../../ROADMAP.md#d3-evolvable-computational-organization)
sets a planning floor of 96 common origins and a 90% power target. Choose
the smallest scientifically meaningful alternative and freeze the comparison
family, direction, sample size and replication plan separately.

## Example sensitivity grid

Suppose 10% of independent founders have a nonzero paired contrast. Among
these non-ties, suppose 75% favor the treatment. For a paired binary
outcome these assumptions imply a gain of five percentage points across
all assignments. This is an illustration, independent of any measured
rates. Require the predicted positive sign in a family of six tests.

```sh
python3 -BS -m tools.eiel assist power --assigned 96 192 384 768 \
  --non-tie-rate .10 --positive-share .75 --family 6 \
  --predicted-positive --given 7 8 10
```

| Assigned origins | Expected non-ties | Per-comparison power |
|---:|---:|---:|
| 96 | 9.6 | 7.35% |
| 192 | 19.2 | 26.60% |
| 384 | 38.4 | 65.20% |
| 768 | 76.8 | 96.25% |

Under these assumptions, 768 is the first **tested grid value** reaching
90%. Smaller untested designs could reach the target. Discrete rejection
boundaries can make power fall when one origin is added. Revisit the grid
under other plausible rates before fixing the design. Keep pilot founders
out of confirmation.

## What changes the answer

Each assigned origin supplies one contrast. Assume independent origins with
common non-tie probability `q` and positive share `s` among non-ties. Keep
ties and early deaths in the assignment count. Repeated fields or branches
within a founder cannot supply extra independent signs.

- At fixed `d` non-ties, wins follow a binomial distribution with parameters
  `d` and `s`. For the smaller sign count `k`, reject if
  `40 × family × sum(C(d,j), j=0..k) < 2^d`. This integer comparison
  applies a strict Bonferroni-adjusted two-sided exact p-value below 0.05.
  `--predicted-positive` additionally requires more wins than losses.
  Without it, either tail counts. The two-sided cutoff stays the same.
- `minimum_positive` gives the winning count needed on the positive side.
  A null value means rejection is impossible. Six tests require at least
  eight non-ties even with unanimous signs. Exactly ten non-ties would
  require ten wins for the predicted direction, with conditional power
  0.75¹⁰ or about 5.63%. Omit `--given` to see fixed counts nearest the
  expected exposures.
- `unconditional_power` averages conditional power over the entire
  binomial distribution of non-ties with parameters `N` and `q`.
  `probability_enough_non_ties` gives the chance of enough exposure
  for rejection to be possible. It is an upper bound on power.
  The calculator supports 1–32,768 assignments. Cutoffs use exact
  integer arithmetic. Probabilities use floating-point binomial sums,
  so extreme tails can round to zero or one.

The test addresses sign balance. An interaction with magnitudes one and
two can have balanced signs and a nonzero mean. Bonferroni controls the
family-wise false-positive rate for valid component tests even when the
contrasts overlap. The grid reports **one comparison's power**. A joint
claim across correlated tests requires a joint design. Plan simultaneous
effect bounds, practical thresholds, controls and independent replication
before interpreting any evidence.
