# Does the selected response track which harvest was informative?

This follow-up uses all 32 origins of the [clock experiment](PLAN.md).
The first panel was already under way when we designed this test. These
are **reused** seeds. The new one-step prehistories, both future schedules
and opposite-order decision test are fixed here before running any of
them. No filtering by survival or response. The development key 1050000013
is excluded from all tests. Technical reruns must keep the original inputs.

## One change in exposure

Keep native tick parity masked. Start every run with the prepared forager
and no additional memory genes. For each of the 32 seeds compare two mild
exposures at risk 144 per 1,024 for 57,600 ticks. At each site both
exposures draw a fresh threshold with probability 4/32. The remaining
28/32 copy the previous threshold in the **one** regime. In **two**, the
remaining draws copy the previous threshold with probability 1/32 and
the threshold two steps back with probability 27/32, on the unconditional
scale. These are the earlier irregular schedules. Coupling uses the same
site draws. The stationary lag-one and lag-two correlations in one are
0.875 and 0.765625. In two they are 0.20 and 0.85. Only two makes the
second lag more informative on this measure.

Verify every mild window from two against the earlier masked arm. The
original growth probes use age three throughout both regimes for consistent
measurement. They do not affect decisions.

At 57,600 fork each source and expose both copies to **new** one and two
schedules at risk 384 for 14,400 ticks. Change only the exogenous hazard.
Keep all inherited and working state, site contents, age, clock and natural
mutation. Use a fresh domain 0x71d2a1 with fixed local time zero and 128
thresholds of prehistory for each site. A given future has exactly the same
site schedule at each tick for either exposure, regardless of occupancy.
The four arms allow comparing training histories within each future.
They are paired outcomes from the same origin. Extinction counts as failure.

## Holding start and end energy fixed

At mild times 52,800, 55,200 and 57,600 inspect the next decision on a
private copy after normal waste diffusion and site update. For each agent
with three or more balances, hold its native features, site, key, current
balance E and all inputs older than three fixed. Use two synthetic histories
whose balances must all lie in 1 to 1,023.

| Older harvest then newer harvest | Three ending balances, oldest first |
| --- | --- |
| +6 then −6 | E+2, E+7, E |
| −6 then +6 | E+2, E−5, E |

The examples assume a debit of one each step. Only the middle balance
differs between the two histories. Score both without advancing either.
Compute the fraction gathering only in the first case minus the fraction
gathering only in the second, pooling probes over the three observations
within each origin. A positive response favors the earlier gain and a
negative one favors the recent gain. Use zero in an origin with no probes.
These are constructed inputs. They need not occur naturally. This test
alone cannot show the controller compared all three balances or identify
which other sensors influenced selection.

## Decision rule

Use two-sided exact sign tests, dropping ties, adjusted by six with
Bonferroni. No other comparison can support a confirmatory claim. Require
positive direction and adjusted p below 0.05. Let Sij be survival after
mild exposure i and hard future j, and Ri the signed response after
exposure i.

1. S11 − S21, matching the one future.
2. S22 − S12, matching the two future.
3. S11 + S22 − S12 − S21, within-origin matching advantage.
4. R2 − R1, preference shift.
5. R2 against zero, preference for the earlier gain.
6. −R1 against zero, preference for the recent gain.

Require 1–3 together for a reciprocal survival advantage and 4–6 together
for a reversal of choice preference. Treat each component separately
otherwise. The sign tests concern directions among non-tied origins.
Report means and all ties. One regime could be easier, or one exposure
might favor broadly robust behavior. The prior site contents, population
composition and genomes can all differ, so a response shift is not direct
evidence of individual learning.
