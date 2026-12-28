# Survival depends on the third past balance across 8,192 simulated founders

28 December 2026 · [Research goal](../../../../../ROADMAP.md#start-here) · [Plan](PLAN.md) · [Admission record](ADMISSION.md)

**Update.** [The completed three-rule experiment](GROWTH.md) found one
blank-growth exception to complete elimination by the scoring change.

## What the recovered GPU panel established

With copy growth, 1,841 of 8,192 populations reached the challenge.
**164 survived with their original readings. Zero survived when scoring
used the second most recent balance in place of the third.** The expected
loss was visible in the pilot, the next 754, the next 1,256 and the final
6,144 origins. These intervals had respectively 3, 20, 25 and 116 intact
survivors. They partition one fixed assignment schedule.

| Change at challenge | Survivors | Intact successes lost | Failures rescued | Intact successes retained |
| --- | ---: | ---: | ---: | ---: |
| Replace third reading with second | 0 | 164 | 0 | 0 |
| Withdraw all marked inputs | 139 | 30 | 5 | 134 |
| Withdraw row-three marks | 159 | 11 | 6 | 153 |
| Independent exchange | 164 | 13 | 13 | 151 |

Exchange preserved the total while changing which 26 origins succeeded.
Removing marked wiring once at entry left many successes intact. Replacing
a reading throughout challenge scoring eliminated all of them. These
interventions differ in timing and scope, so their magnitude alone cannot
locate where the memory is stored.

Excluding the known 38 leaves 161 intact successes. Substitution lost
131 more than full withdrawal, 150 more than row-three withdrawal and
148 more than exchange. Between 107 and 131 intact successes in this
extension would survive all three structural changes separately and
fail on substitution. The recovered intact pair and withdrawal pair
agree with the original five-arm outcomes. Each founder counts once.

### Sensitivity to shared random inputs

The [planned exclusion](EXPANSION.md) of all 131 indices touched by a
cross-role key cannot by itself guarantee a positive 131-loss gap against
full withdrawal. Removing the 66 affected field positions instead leaves
a gap of at least 65. Neither calculation proves independence.

A **post hoc** refinement uses the audited 792 and 2,048 prefixes.
The three successive intervals after the pilot contain 12, 21 and 98
indices touched by collisions anywhere on the full schedule. Full withdrawal
retains 14, 17 and 100 intact survivors there. Even if every touched
index were an intact survivor retained after withdrawal wherever possible,
at least 2 + 0 + 2 = 4 would remain. The corresponding lower bounds are 19
for row-three withdrawal and 17 for exchange. [The calculation](analyze.py)
excludes the pilot from every bound.

The 2,048 comparison alone contains 25 additional intact successes beyond
the first 792. Substitution lost all 25. Removing all marked inputs lost
eight and rescued one, row-three removal lost one and rescued two, and
exchange lost four and rescued two. This tests the [copy prediction](EXTENSION.md).
The first 8,192 panel covered copy growth. [All three rules](GROWTH.md) are now available.

## Which populations survive depends on how memory grows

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

## Duration on the expanded copy cohort

The first pair run on the repaired adapter completed all 16,384 rows
and agreed with the two recovered pairs. Together they identify the
[registered comparisons](TRIANGLE.md). On 8,192 origins the withdrawal
plus intact panel recorded 231,253,161 logical ticks. Withdrawal plus
substitution recorded 228,974,882. Their difference of 2,278,279 is
entirely in the challenge, since development was identical. It amounts
to 1,237.5 extra ticks per entrant out of a possible 14,400.

| Comparison against substitution | Entrants | Extra ticks | Per entrant | Possible net advantage among joint failures |
| --- | ---: | ---: | ---: | ---: |
| Intact, all 8,192 | 1,841 | 2,278,279 | 1,237.5 | −83,157 to 2,278,279 |
| Withdrawal, all 8,192 | 1,841 | 1,960,914 | 1,065.1 | −40,547 to 1,960,914 |
| Intact, additional 7,400 | 1,680 | 1,963,909 | 1,169.0 | −66,350 to 1,963,909 |
| Withdrawal, additional 7,400 | 1,680 | 1,732,685 | 1,031.4 | −23,993 to 1,732,685 |

With the first 792 removed, 141 intact successes and 122 withdrawal
successes disappeared under substitution. The positive duration
difference persists. Each interval still includes zero, so we cannot
establish an advantage among populations that died in both versions.
The expanded cohort and its nested prefix do not constitute independent
replications. Rate and elapsed-time comparisons exclude the inherited
progress counters described in [the recovery notes](ADMISSION.md).

## The 2,048-founder growth comparison

The [extension](EXTENSION.md) added 1,256 origins to the first 792.
Each rule produced 287 entrants on these additional origins. Matching
counts alone cannot establish that the same founders entered.

| Rule | Intact survivors, all 2,048 | Intact survivors, additional 1,256 | Survived substitution, additional 1,256 | Exchange losses / gains, additional 1,256 |
| --- | ---: | ---: | ---: | ---: |
| Blank | 28 | 19 | 0 | 2 / 1 |
| Copied signs | 48 | 25 | 0 | 4 / 2 |
| Fresh signs | 31 | 23 | 0 | 3 / 2 |

The substitution left zero survivors across all 2,048 under every rule.
On the additional 1,256, the loss gap over exchange was 17, 21 and 20
respectively. It stays positive after removing any eight origins touched
by shared keys. Under copy, the gap over all-mark withdrawal was 17.
Removing the eight leaves at least nine. The separate fresh wiring test
failed before audit, leaving both marked withdrawal comparisons open on
the extension.

**The zero-overlap prediction failed.** Two of the additional founders
survived under both blank and fresh signs. Five survived under blank
and copy and five under fresh and copy. These counts include any
three-way successes. Between zero and two founders succeeded under all
three. The 67 successes therefore belong to 55–57 distinct origins.
Of those, 43–49 succeeded under exactly one rule, or 78.2–86.0% using
the same feasible overlap for numerator and denominator.

Across the entire 2,048, 90–92 distinct origins survived under at least
one growth rule. Between 73 and 79 survived under exactly one. These
are bounds derived from paired evidence. The 2,048 founders are nested
within the 8,192 copy experiment and must not be added to its denominator.

## What remains measurable after the worker failures

The [incident record](ADMISSION.md) explains why the paired row-three
duration run and the fresh wiring run supply no evidence. The exchange
duration pair was not launched. The earlier five-arm copy panel and
three complete pairs do identify the **direction** of the remaining
duration differences. This is a post hoc bound.

For each matched two-arm panel, the difference between logical and
physical work was 111,845,181 ticks. In the [native receipt accounting](../cuda/production.py),
the two logical rows can save at most one copy of their common
development history. Splitting them across invocations can reduce that
saving. Therefore development took at least 111,845,181 ticks. The
substitution arm used 113,506,984 logical ticks including development,
leaving at most 1,661,803 challenge ticks.

Each of the 1,841 entrants executes at least one challenge tick. Each
survivor accounts for another 14,399. With 159 survivors under row-three
withdrawal and 164 under exchange, the lower bounds on extra challenge
work relative to substitution are **629,479** and **701,474** ticks.
The five-arm total minus intact, full withdrawal and three times
substitution fixes the sum of those two advantages at 4,498,116 ticks.
The respective possible ranges are 629,479–3,796,642 and
701,474–3,868,637. Their exact individual values remain unresolved.
These bounds concern all entrants, including survivors. They cannot
establish a duration advantage among joint failures.

## What the two recovered jobs resolved

See the [later observation](ADMISSION.md#later-observation-of-the-two-failed-jobs).
The following results supersede the open contrasts above.

* On the 1,256 extra fresh origins, loss of all marks cost two
  survivals and rescued two failures. Row-three removal separately
  cost two and rescued two. The affected origins need not be the same.
  Substitution cost 23 and rescued none. Each loss gap of 21 remains
  at least 13 after dropping the eight potentially affected indices.
* In the full copy cohort, row-three removal followed by ordinary
  scoring accumulated **2,203,205** more challenge ticks than
  substitution. The five-arm equation then leaves **2,294,911** for
  exchange. These are separate treatment arms. The second difference
  follows by subtraction, without running another exchange comparison.
  Both fall inside the previously reported bounds.

The two advantages average 1,196.7 and 1,246.6 ticks per entrant.
On the additional 7,400 origins they are 1,918,477 and 1,973,246 ticks
in total. The full-cohort bounds for populations dying in both conditions
still include zero (lower endpoints −86,236 and −66,525). A net duration
advantage in those failures remains unproven. Run [duration.py](duration.py)
to reconstruct all sums and [analyze.py](analyze.py) for paired survival.
