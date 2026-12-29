# The same edit can help or hurt a family

[Plan](PLAN.md) · [Starting populations](../richer/gapfork/population.csv) · [Every contrast](families/results.json) · [Transmission test](TRANSMISSION.md)

**One selected family shows a reversal. The other loses a benefit.**
For each marked resident we ran 8,192 possible futures from the same
population, under both timings and both memory variants. We counted a
family as present if the resident or at least one descendant was alive
after 1,791 ticks. A surviving mutation still counts. The same 8,192
future seeds link the four treatments within a population.

| Pool | Switch timing | Retain alive | Clear alive | Difference in percentage points | Approximate 95% interval |
|---|---|---:|---:|---:|---:|
| 12000095 | Between | 1,459 | 1,202 | +3.14 | +2.12 to +4.15 |
| 12000095 | After | 1,336 | 1,517 | −2.21 | −3.24 to −1.18 |
| 12100096 | Between | 648 | 463 | +2.26 | +1.55 to +2.97 |
| 12100096 | After | 592 | 605 | −0.16 | −0.90 to +0.58 |

Between means that the rule can change only between adjacent signed
offers without a pause. After moves that risk to offers following a
pause. The first signed offer uses the same hazard in both arms.
The expected scheduled risk after the first offer stays at 1/32.

The change in the benefit of retention was 5.35 percentage points
(3.90 to 6.80) in the first pool and 2.42 (1.39 to 3.44) in the
second. Both halves independently had the predicted direction.
The second pool's small negative estimate after pauses is compatible
with benefit as well as harm. Only the first gives clear evidence
for both signs. The first controller naturally clears its strong
state on a blank, the second keeps it. Neither was selected on
these outcomes.

## Checks and boundaries

The only functional edit selects a destination on a refused blank
from one strong state. The resident reached that address in at
least 7,139 of 8,192 futures in every treatment. The paired files
also count address visits in descendants, where mutations may have
changed the meaning of that address. The edit can affect other
histories. It changes what offspring inherit as well as the
original resident's choices.

The difference in mean living family size was +1.590 and −0.843
for the first resident, +0.637 and +0.001 for the second. Income
and births summed over the entire family reflect both productive
behavior and how many relatives live long enough to act. A change
in total family energy cannot be interpreted as a change in the
individual's efficiency.

Intervals use the sample standard error of paired differences,
including the difference of differences, with a normal multiplier
of 1.96. The raw presence comparisons also have exact two-sided
sign tests excluding ties. The intervals describe variation among
possible futures of these particular residents. Common seeds do
not force identical later events once different paths consume
different numbers of random draws. No test here establishes
prevalence across the broader population.
