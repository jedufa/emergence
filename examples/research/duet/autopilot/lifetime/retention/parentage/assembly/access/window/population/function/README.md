# An old reading affected actions before and after the same controller disappeared

29 December 2026 · [Registration](PLAN.md) · [Results](results.json) ·
[Missing pairs](../README.md) · [Parent observations](../../../../../README.md)

**21 of the 249 new controller types that returned** had a delayed
effect on action in a life before a complete disappearance and again
in another life after it. Sixteen passed the stronger test with at
least 24 intervening updates on each side. Both predictions passed
in one historical survivor. The greatest delay supported on both
sides of one gap was **288 updates**.

A probe replaces one private balance by its preceding value. Count a
change only when the original and new action each win strictly, and
the action is the first different choice. The later readings through
that choice are the individual's own. Each individual started with
a new private state. The repeated observation concerns the ability
of an acquired reading to affect an action in a different life.
There is no transfer of the earlier individual's acquired information.

## Compare neighboring episodes of the exact inherited pair

Use all 532 gaps in the 249 pairs. An opportunity requires an observed
post-entry life long enough on each side. This is only an upper bound
on exposure because the relevant readings can be equal. The first
changed reading may be update two. The shortest possible life is the
delay plus three choices. Columns after opportunity refer to gaps
with an effect on both sides, unless they explicitly count types.

| Delay at least | Opportunities | Gaps | Types | Same transition | In returning birth | Either side affected parentage |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 460 | 27 | 21 | 25 | 15 | 3 |
| 12 | 432 | 26 | 20 | 22 | 14 | 3 |
| 24 | 403 | 19 | 16 | 16 | 7 | 2 |
| 64 | 376 | 10 | 9 | 8 | 3 | 2 |
| 83 | 331 | 9 | 8 | 7 | 2 | 1 |

A matching transition means the same ordered pair of original and
altered actions. The timing and circumstances may differ. The returning
birth column requires one of the children who closed the gap to show
the effect. Other cases can involve later carriers. Parentage concerns
the one-tick comparisons from the original assay. It can go either way.

At six updates the two-sided cases involved 483 distinct decisions.
The longest intervening population absence was 2,252 ticks. At 83
updates 95 decisions remained and the longest absence was 1,094 ticks.
The longest absence and the longest shared memory delay can occur in
different cases. Counts in the table are nested.

## Other definitions

Using the short motor response, 19 of 217 returning new responses
passed at six and 14 passed at 24. For full pairs present at entry,
only one of 29 returning types passed at six or 24, and none at 83.
The original entrants lack comparable whole-life records. Only their
post-entry successors could contribute observations.

All recorded probes come from an earlier assay. The new result joins
the decision times with individual lifetimes and complete absences.
The selected archive, repeated relatives and unequal opportunities
rule out interpreting these rates as estimates for all populations.
No test here establishes that the altered choice was better.

## Reproduce

Use the [previous historical records](../../README.md#reproduce) for
`work` and `observations`. The two additional historical builds must
agree with each other and the earlier archived digest. On a shared
runner the initial 360-second observation deadline expired. Increasing
only the wall-clock allowance allowed the unchanged builds to finish.

```sh
p=examples.research.duet.autopilot.lifetime.retention.parentage
m=$p.assembly.access.window.population.function
parentage=$(mktemp -d)
python3 -BS -m "$m.replay" --work "$parentage" --timeout 2400
python3 -BS -m unittest "$m.test_timeout" "$m.test_function"
python3 -BS -m "$m.run" --work "$work" --observations "$observations" --parentage "$parentage"
```
