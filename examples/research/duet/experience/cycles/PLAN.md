# Can the same populations repeatedly change which harvest they use?

New matched origins after observing the [irregular timing](../aperiodic/CROSSOVER.md)
and [random-policy return](../return_path/PLAN.md) results. Different
timings shifted preferred input age across 29 of 32 first-panel pairs.
The selected random-policy family switched once and died on return.
Neither result answers this new question. No reclassification of the
earlier results. These are new prepared, free-storage origins. Remove
the direct clock signal, keep the same pre-specified prepared founder
policy and start both memory strands empty. Allow blank additions,
deletions and point edits as in the irregular experiment. The initial
response supplies a way to gather and rest, not a way to use the past.

## Conditions

Run **24** seeds 3850000031 + 11717*i, i from 0 to 23, under both 121
and 212. Digits indicate which harvest is more predictive in the two
irregular schedules. No stopping based on outcomes, no excluded starts.
Use identical technical retries only. Keep risk at 144/1024 throughout
three periods of 57,600 ticks. At each change redraw the exogenous
threshold stream only, retaining the entire population, earlier circuit
state, resources, clock, IDs and subsequent mutation. Prehistory and
common random numbers are as in the clock study, with phase domain
0x71d2e8 plus zero-based period. End at 172,800 or extinction. No
separate survival challenge or transfer of winners between paths.

For each period R is the fraction gathering only on earlier gain minus
only on recent gain, using the [opposite-order](../aperiodic/CROSSOVER.md)
private comparison over the last three 2,400-tick windows pooled within
origin. Take zero for a missing denominator. Also measure the same
difference in the [common contexts](../aperiodic/GARDEN.md) using the
agent's inherited native policy and a fresh working state, at each end.
This eliminates site composition and stored inputs from that observation.
The same measurement with the fixed reference is descriptive. All choice
tests are private. Only the autonomous world advances.

## Decisions fixed before these runs

For each of the two measures separately compute five differences per seed,
using X for the 121 scores and Y for 212.

1. Y1 − X1, predicted initial difference.
2. X2 − Y2, predicted difference after the first switch.
3. Y3 − X3, predicted difference after returning.
4. X2 − X1 plus Y1 − Y2, within-origin change at switch one.
5. X2 − X3 plus Y3 − Y2, within-origin change at switch two.

Use two-sided exact sign tests dropping ties, factor ten for the two sets.
Require positive direction and adjusted p below 0.05 for each effect.
All five must pass for a population-level tracking claim on that measure.
Crossing signs is a separate, stricter descriptive question. Count paths
with all three signed preferences in the predicted direction by more
than 0.10, and also the number passing on both measures. Report each
denominator, including missing probes, ties and extinctions. If there are
any paths passing both, select the first ordered by seed then 121 before
212 and check a solo replay. This concerns successive generations, not
within-life learning. Report failures regardless of how appealing a
selected trajectory looks.
