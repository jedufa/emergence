# Does an older harvest still matter after extra timing is flattened?

Exploratory CPU follow-up, 28 December 2026. We chose this question after
seeing [the matched results](../README.md) and before running the new
substitutions. This is a mechanism check within existing histories.
It adds no founders and does not change any registered comparison.

## Freeze the cases

Retain every signed-harvest, usable-delay history that reached the challenge
in the [matched table](../data/main.csv). Include all 27 entrants, even
those that subsequently died, in assignment order. The other 69 of 96 have
no live challenge to test. Among the 27, five survived both intact fields
and both timing removals. Their seeds are 1687442348, 1687619363, 1687701970,
1687843582 and 1687867184. These five are the focal cases. The original-field
survivor 1687572159 failed on the alternate field and remains in the 27.

Report the earlier [exception 1647796272](../../data/main.csv) separately
using its three-phase, signed-harvest, usable-delay row. Never pool it with
the 27. Bind the input bytes by SHA-256.

| Source | SHA-256 |
|---|---|
| Matched | `2f9d8c3cff700ed856fb8eaac32ec1531a9934170c2d28798fd27c26560e42f0` |
| Earlier | `9cadf0cc6b72c65e5e24f8fa7069d10078b4f7b66f9fb13e7e0d4b216f3c450e` |

## Cross the two interventions

For each case use the same intact development to tick 57,600, then fork
16 challenges of at most 14,400 ticks. Cross the original and alternate
fields, usual and flattened timing at scoring, and four readings.

- Preserve every observation.
- Replace only the second-most-recent harvest with the latest.
- Replace only the third-most-recent harvest with the latest.
- Replace only the fourth-most-recent harvest with the latest.

The most recent reading is position one. Leave absent readings at their
ordinary initial values. Apply each substitution privately at scoring on
every eligible decision. Reconstruct the joint intervention in one pass,
using the same unaltered history. Flattening removes extra delays at
scoring while ordinary row-to-row transmission still takes a tick.
Retain queue updates, inherited timings, fees, newborn reset, mating and
mutation rules. Later actions, observations and realized costs may diverge.

## Evaluate

Predict that replacing the third reading will also remove survival on
both flattened fields in the five focal cases. Preserve counterexamples.
For each intervention report survivors by field and on both fields.
Show losses and rescues relative to the no-substitution branch at the same
field and timing. Report the fate of each focal case and the earlier
reference separately, including the second and fourth substitutions.
The adjacent positions test how specific the effect looks. They may also
be important. Do not select a winning contrast or attach p-values.

Survival means positive final population at tick 72,000. The five cases
were chosen for their outcomes. Repeated fields and branches are dependent.
A loss would show that this substitution affects survival even when extra
timing is unavailable at scoring. It cannot identify a unique circuit or
show that timing was dispensable during development.

## Engineering controls

Use at most four CPU workers. Run synthetic checks and require exact
reproduction of the source rows, including development, all five existing
challenges and their state digests. Repeat every new branch with the
alternate build. Compare all recorded counters and endpoint digests.
Preserve discrepancies, stop on a technical failure and withhold scientific
conclusions until both builds agree. Keep the primary panel immutable.
