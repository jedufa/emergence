# Two states set a high bar on these packets

[Trial](../PLAN.md) · [Frozen benchmark](PLAN.md) · [Transfer addendum](TRANSFER.md) · [All maxima and ties](results.json)

**The strongest two-state policy scores at least 72.75% on both
changed middle phases of T1, and a different policy reaches 77.15%
on T2.** Requiring one policy to handle both tasks lowers the best
worst phase to 69.98%. On T2 a bad meal on the positive cue reveals
that middle food currently pays. One bit is enough to exploit it.

These are ceilings on the specified schedules. The benchmark can
choose a single table after seeing all results, separately for each
objective. It never switches tables between lives, polarities or
phases. Each task has 64 pairs of opposite starting conditions.
All scheduled decisions count, including the lethal choice. Future
opportunities lost to death score zero. The target determines accuracy
and the actual food determines payment, even when they differ.

## Exact results

For middle accuracy maximize the smaller of the two changed-phase
fractions while requiring at least 90% correct on all scheduled
extremes. Removing the extreme requirement gives the same maxima.
For energy maximize total net over all 128 lives without a threshold.
Each row below represents an achievable combination.

| Task and objective | Net | First changed phase | Second changed phase | Extremes | Survived |
|---|---:|---:|---:|---:|---:|
| T1 middle | 13,180 | 1,441 / 1,912 | 745 / 1,024 | 4,608 / 4,608 | 128 |
| T1 energy | 13,350 | 1,434 / 1,912 | 740 / 1,024 | 4,591 / 4,608 | 127 |
| T2 both | 11,415 | 795 / 920 | 395 / 512 | 6,924 / 6,924 | 128 |
| T2 middle tie | 11,322 | 795 / 920 | 395 / 512 | 6,924 / 6,924 | 128 |

The first two rows are the complete T1 tradeoff between energy and
worst changed-phase accuracy under the extreme constraint. A result
combining both separate maxima would itself exceed that tradeoff.
The third row alone defines the T2 frontier. The T1 policy maximizing
middle accuracy starts by declining the middle. It opens the option
after a negative cue and closes it after a bad middle meal. The T1
energy winner uses the same rule with the other starting guess.

Of the 28,224 tables, 1,392 qualify on extremes for T1, 3,194 for T2
and 1,277 for both. In the unchanged-table transfer test two tables
tie at 669/956. Both net 11,988 on T1 and 8,655 on T2. An example
starts by gathering the middle. After each harmful middle meal it
skips the next middle offer, then tries again. The same table must
meet the extreme requirement separately on each task.

## What makes the T2 result possible?

This [follow-up](mechanism.json) was added after seeing the maxima.
The energy winner always takes positive offers and skips negative
ones. Start with middle gathering off. A harmful positive turns it
on. A harmful middle turns it off. Other observations leave it alone.
Reversing only the starting guess gives the other middle winner.

* In a paying packet exactly one positive harms. Even a controller
  starting with middle gathering off turns it on at that meal.
  Every missed middle occurs before the exceptional positive.
* In a harmful packet every positive pays. An animal gathering the
  middle learns to stop on its first such meal. The exceptional
  negative is irrelevant because the controller always rests there.

The bit therefore equals the current rule at the end of every packet.
[Checking all packet orders](mechanism.py) verifies both starts for
1,680 distinct packets of each polarity. In each changed phase, one
member of every pair enters harmful conditions and makes exactly one
middle error. In the opposite member, the number of early middle
offers before the exceptional positive totals 61 and 53 across the
two phases respectively. Hence 64 + 61 and 64 + 53 misses explain
the two scores exactly. Later packets within the same phase introduce
no more mistakes.

Preventing just the transition on a harmful positive in the initial
state cuts middle accuracy to exactly half in every phase and net
energy from 11,415 to 5,770. All 128 lives still survive and every
extreme action remains correct. The intervention changes no payments
for a given action. This readout of physical evidence from an extreme
cue makes comparisons across tasks sensitive to their different rules.

## Scope and verification

For each state the threshold action masks are 0, 1, 3, 7, 6, 4.
Each of the three cue columns needs a binary destination on no rise.
A gathered cue can additionally have a different destination on rise.
Thus the masks allow 8, 16, 32, 64, 32 and 16 distinct rows, totaling
168. The two ordered rows cover 168² tables including either starting
guess by labeling. Treating the middle as an unpaid blank would omit
legal controllers. On T1 a negative harvest cannot yield a rise and
a positive harvest cannot fail. Eliminating their impossible destinations
leaves 72² descriptions. These counts include unreachable states and
do not count distinct behaviors.

In each reported code, the two rows are separated by a dash. The
first digit of a row is its mask. The remaining two hexadecimal
digits pack binary destinations into bits 0 through 5 in increasing
cue order, no rise then rise for each cue. Rest rises are fixed to
zero. Start in the first row. The T2 energy winner is 410-639 and the
single-transition intervention is 400-639.

[scan.cpp](scan.cpp) tests each controller independently. A second
[evaluator](audit.py) reconstructs all 18,448 packet rows from the
EIMF 1.1 draw addresses and simulates all controllers together with
one integer bit position per table. It uses signed energy minus one
to detect death and reconstructs net from meal, loss and tick counts.
All counters agree for all tables. The frozen input and raw score
digests are in the results. From the repository root with Python
and g++ supporting C++17, run

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.middle.bound
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/middle/bound
python3 -BS -m unittest "$m.test_bound"
python3 -BS -m "$m.run" | cmp - "$d/results.json"
python3 -BS -m "$m.mechanism" | cmp - "$d/mechanism.json"
```

These bounds apply to deterministic two-state threshold controllers
with the same inputs and physical accounting. Exceeding one bound
would leave three-state policies and other observation models open.
It would not establish transfer to new schedules or a particular
mechanism of learning.
