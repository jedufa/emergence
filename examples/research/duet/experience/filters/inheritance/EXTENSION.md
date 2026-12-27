# Which populations need a new mutation to survive?

A striking result in population 4082144908 does not describe the ten
survivors of the [independent repeat](../../origin_link/independent/README.md).
**All ten survived even when every new mutation was disabled at the
risk increase.** The selected population used a much less reliable
route. It sometimes survived after acquiring one particular connection
during high risk. The two routes can produce the same comparison of
energy readings.

## The selected failure relied on particular mutation draws

The [point-stream plan](STREAMS.md) reuses the same population but
couples 1,024 new food fields with 1,024 different schedules of point
mutations in extra memory. None of the other random streams was
deliberately reassigned. Later decisions and births can change.

| On the same 1,024 fields | Survived | Wins over varied | Losses | Ties | Adjusted p |
|---|---:|---:|---:|---:|---:|
| Original point draws | 21 | 21 | 1 | 1,002 | 0.00003290 |
| Varied draws, no help | 1 | — | — | — | — |
| Varied, supply +1 on 171459.1 | 35 | 35 | 1 | 988 | 3.23 × 10⁻⁹ |
| Varied, third reading replaced | 0 | 0 | 1 | 1,023 | 1.0, missed |

All 4,096 cases matched the birth. With varied draws, five fields
already produced the +1 and needed no supplied change. None of those
five unassisted histories survived. The comparison with the third
reading replaced is shown in reverse order here. [Tests](streams/contrasts.csv)
use the predeclared two-sided sign test and factor three. [Controls](streams/controls.csv)
include the alternate replay and the zero-mask agreement check.

[All starts 1](streams/episodes_0.csv) · [2](streams/episodes_1.csv) ·
[3](streams/episodes_2.csv) · [4](streams/episodes_3.csv)

## A second birth reached the same wiring

On food field 3940316921, position 45 on both strands of child
171459 stayed at zero. Supplying +1 in this birth actually lost
the one varied recovery. A [reconstruction](alternative/README.md)
following the predeclared ranking for this selected case found a
later +1 at position 45 in **171944**, 688 steps later. Again row 3
changed from C−2B to C−B while row 2 kept A−B. The change arose in a
different lineage of extra memory. All 850 final strands came through
that child's second copy. All survivors had 171459 in their family
trees but none inherited a memory strand through that earlier child.

Restoring the zero in 171944 ended the history at 59,003. Keeping
the change gave 425 agents at 72,000. The rest of the evidence limits
that claim sharply. There were 36 living agents just after this birth.
We [changed their future food supply](LATER.md) immediately on 128
new fields, before the child made its first decision.

| After the birth | Unchanged food | New fields surviving |
|---|---:|---:|
| Ordinary, keep +1 | 425 alive | 0/128 |
| Ordinary, undo | 0 | 0/128 |
| Freeze new mutations, keep +1 | 0 | 1/128 |
| Freeze new mutations, undo | 0 | 0/128 |
| Freeze, keep +1, replace third reading | 0 | 0/128 |

Every [planned comparison](later/contrasts.csv) missed with adjusted
p = 1. Both original continuations reproduced their earlier endpoint
hashes and aggregate activity. This is strong dependence in a selected
trajectory and poor transfer to immediate food changes. [Pre-fork
observations](later/prefix.csv) · [all continuations](later/episodes.csv)
· [timing follow-up](TIMING.md)

## A different pattern in independently evolved populations

Before reviewing the new founder results we [specified](RESILIENCE.md)
two separate groups. Eleven origins qualified by one or both measurements
made before challenge. One successful origin, 3951426080, was missed
by both. We report that case separately because its admission depended
on its outcome.

| Eleven flagged origins | Original fields | Four new fields each | Origins alive on all four |
|---|---:|---:|---:|
| Intact | 9/11 | 43/44 | 10/11 |
| Change point draws | 11/11 | 39/44 | 9/11 |
| Stop new mutations | 11/11 | 43/44 | 10/11 |
| Stop new mutations, replace third reading | 0/11 | 0/44 | 0/11 |

The missed origin survived its own field and all four new ones in
each of the first three conditions and failed all five in the last.
The nine flagged successes did the same. Their inherited populations
could sustain reproduction without further mutation in these tests.
Existing variation can still segregate and undergo selection. We did
not turn off mutation during development.

The two false alarms are informative. On their own food fields,
both died intact but survived with changed point draws and with no
new mutations. On four new fields, 3958944355 gave 3 intact, 1 varied
and 4 frozen successes. Population 3959701033 gave 4, 2 and 3.
Together their two opposing changes explain why 43/44 under ordinary
mutation and 43/44 when frozen were **different outcomes**. The four
shared fields are repeated conditions within origins. These comparisons
do not establish a general advantage to suppressing mutation.

[Origin summaries](resilience/origins.csv) · [all 240 endpoints](resilience/episodes.csv)
· [windows 1](resilience/windows_0.csv) · [2](resilience/windows_1.csv)
