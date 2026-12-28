# Which populations survive depends on how memory grows

28 December 2026 · [Research goal](../../../../../ROADMAP.md#start-here) · [Plan](PLAN.md) · [Admission record](ADMISSION.md)

On 754 simulated founders beyond the pilot, 32 populations survived
the challenge under at least one of three growth rules. **All 32 lost
that success when scoring used the second most recent balance in place
of the third.** The substitution produced no new survivors under any
rule. With the original readings, **28 of 32** succeeded under only
one growth rule. Which populations reached the end depended strongly
on how their controllers grew.

These conclusions use complete native GPU audits only. The panels share
the same initial conditions and food fields. Count each founder once per
comparison. This fixed, exploratory sample cannot establish a general
advantage for copying, a specific neural implementation or individual
learning. Replacing a signal also changes how it is used. Whether the
critical feature is the information itself, its timing or a correlated
effect of scoring remains open.

## What changed at the challenge

All 792 assigned founders were retained, including developmental deaths.
The first 38 had already been studied. The table excludes those 38 by
subtracting the matching pilot margins and paired cells. One field was
used per founder. Each entrant reached 57,600 ticks before branching
into up to 14,400 further ticks. Each intervention cell shows losses / gains. These count
a control survivor lost and a control failure rescued on the same origin.

| Growth rule | Entered | Survived intact | Second in place of third | All marks withdrawn | Row three marks withdrawn | Independent exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blank | 154 | 8 | 8 / 0 | — | — | 0 / 0 |
| Copied signs | 154 | 20 | 20 / 0 | 6 / 0 | 2 / 0 | 1 / 2 |
| Fresh signs | 152 | 8 | 8 / 0 | 2 / 1 | 1 / 0 | 1 / 3 |

Blank growth creates no marked inputs to withdraw. The two other rules
use copied or independent signs at the eligible locations. Removing marks
at challenge entry does not erase their developmental effects. A physical
row and a past balance reading are different experimental targets.
Among the 20 intact copy survivors, between 11 and 14 would survive all
three structural interventions yet fail on reading substitution. For fresh
signs the corresponding bounds are 4 to 6. These ranges follow from the
loss counts without assuming that losses hit different founders.

## Which successes overlap

| Intact survival pattern | Additional 754 | All 792 |
| --- | ---: | ---: |
| Blank only | 6 | 6 |
| Copy only | 16 | 18 |
| Fresh only | 6 | 6 |
| Blank and copy only | 2 | 3 |
| Copy and fresh only | 2 | 2 |
| Blank and fresh only | 0 | 0 |
| All three | 0 | 0 |
| None | 722 | 757 |

No fresh and blank success coincided. This fixes the triple intersection
at zero, so the [registered bounds](JOINT_PLAN.md) collapse to exact
counts. With copy instead of blank the additional origins gained 18
survivors and lost 6. The same counts occurred against fresh, although
the two reference groups were disjoint. The 36 successes across the
three rules came from 32 distinct origins.

With exchange enabled for fresh signs, the pilot's single success came
from the same origin as the one blank survivor. **This overlap did not
recur** on the 754 additional origins. All 10 fresh-exchange successes
fell outside the 8 intact blank successes. Exchange rescued three intact
fresh failures and lost one intact fresh success. Only three of the
ten were rescues.

Across all 792, blank, copied and fresh growth respectively produced 9,
23 and 8 intact survivors from 161, 161 and 159 entrants. None survived
the substitution. There were 35 distinct successes under any growth
rule and 30 under exactly one. [Archived comparisons](history.py)
also show that loss of the third reading was disruptive in separate
assignment sets. The historical 512-founder study ranked blank ahead
of copy, with 14 and 9 survivors. The rank reversed in this cohort.

## Reproduction

Run `verify.py`, `analyze.py`, `duration.py` and `history.py` with
`python3 -BS` from this directory. The private evidence custodian
can also run `python3 -BS check_exports.py DIRECTORY`. That check
matches exact ERG-approved exports to published fields and digests.
Native receipt bytes stay on the GPU host.

The [copy](data/copy792.json), [blank](data/blank792.json),
[growth](data/growth792.json) and [fresh intervention](data/signs792.json)
records establish the results above. The [pilot](data/combined.json)
and [overlap follow-up](data/intersection.json) supply the known prefix.
All common counts agree. Held snapshots are logging records only.

## Do populations last longer even when they eventually die?

The four [registered pairs](SMALL_PANELS.md) and the original five-arm
copy panel identify every difference in total challenge duration on the
792 origins. The table includes the pilot. All 161 entrants share the
same development histories within this comparison. Positive values mean
longer duration than after substituting the second reading for the third.

| Condition | Survivors | Extra ticks | Extra ticks per entrant | Possible net extra ticks among joint failures |
| --- | ---: | ---: | ---: | ---: |
| Intact | 23 | 314,370 | 1,952.6 | −16,807 to 314,370 |
| All marks withdrawn | 17 | 228,229 | 1,417.6 | −16,554 to 228,229 |
| Row three marks withdrawn | 21 | 284,728 | 1,768.5 | −17,651 to 284,728 |
| Independent exchange | 24 | 321,665 | 1,997.9 | −23,911 to 321,665 |

All four duration differences favored retaining the original reading.
**The stronger prediction was unsupported in every comparison.** Each
interval includes zero. For example, 23 additional intact survivors could
account for up to 331,177 extra ticks, exceeding the measured 314,370.
Population survival duration is distinct from individual lifespan.

The intact difference is directly recoverable by subtracting 20,281,165
logical ticks for withdrawal plus substitution from 20,595,535 for
withdrawal plus intact scoring. The common development and withdrawal
terms cancel. [The other contrasts](DURATION_PLAN.md) use the five-arm
sum and the two further pairs. The four paired GPU executions each saved
9,879,361 physical ticks relative to logical work. That saving does not
enter the duration estimates.
