# Can a measurement taken before the shock predict survival?

This is the last panel of the series. The [first repeat](VALIDATION.md)
had 7 intact successes in 256 independent origins and none in either
restricted condition. The four planned comparisons missed the adjusted
cutoff. In a separate exploratory analysis the seven survivors had the
highest pre-challenge carrier fractions among the 256. This analysis
used three kinds of output rather than the isolated triangle. We have
seen these outcomes, the discovery set and the first assignment tests.
The threshold below is informed by that exploration. **Neither previous
set enters this test.** Do not retune on the new observations.

## Pre-specified flags

Use **512 new seeds** 4080000017 + 16127 × i, i = 0,…,511, one
S2400 history and the same two short-access challenge copies as
[before](VALIDATION.md). Keep all seeds, including extinctions.

Determine an agent's six impulse coefficients from the unmodified
acyclic energy network, treating clipping as the identity for this
classification only. For each unit orient them by multiplying by the
sign of the rest weight minus the gather weight. A carrier has at least
one unit with coefficients exactly (0,−1,1), (1,−2,1) or (−1,0,1)
and zero at older positions. Count each carrier once. A and B here
refer to the newest and second newest balances, C to the third. The
three expressions are C−B, A−2B+C and C−A. Counting coefficients on
the actual inherited wiring does not prove a specific agent used the
information correctly. Apply no magnitude, age or ancestry filters.

Use only the population at 57,600, before any challenge decision,
to flag **at least one third of living agents carrying a pattern**.
Compare to the existing signed response flag at 25% over the last
7,200 mild steps. Evaluate only among challenge entrants. Require
agreement of two independent counts using native states and exact
integer propagation. Also check the original unmodified measurement
driver for the eight seeds with index divisible by 64. No observer
changes a trajectory or a probability.

## Four tests

* Positive association of the one-third carrier flag with survival
  to step 72,000 among entrants.
* The same for the old signed response flag.

Use one-sided Fisher exact tests as before. Report every miss and
false positive, and the contingency tables. Describe the fraction of
survivor/failure pairs ranked correctly by each continuous score
(tied pairs get half credit). No superiority claim between scores.

* Intact versus access to two readings, survival at 72,000.
* Intact versus substituting only the third reading, same endpoint.

Use two-sided exact sign tests dropping ties over all 512 pairs.
Multiply all four p values by four, capped at one. Use the adjusted
0.05 cutoff. Require more intact successes for an advantage. Include
the full matched table, regardless of ties. Do not select or replace
any seed after seeing its outcome. Repetitions and reanalysis do not
increase the sample. This is a same-law replication, without external
ecologies. The predictor uses no champion and is never part of fitness.
