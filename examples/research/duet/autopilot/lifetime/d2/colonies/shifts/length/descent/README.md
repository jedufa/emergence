# The useful long-gap change came earlier

[Roadmap D2](../../../../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[Variable interruptions](../PLAN.md) · [Trace plan](PLAN.md) ·
[Descendants](DESCENDANTS.md) · [Earlier edits](PRIOR.md) ·
[First carriers](PRECURSORS.md)

**Both selected populations evolved a transition that stayed in
the same state on another blank.** These early changes were invisible
on every history with isolated blanks. The mutations that finally
completed the exact six-state behavior already helped on isolated
blanks. This separates two useful steps that a terminal census alone
cannot order.

The case selection was retrospective. Pool 9000263 ended with 13
exact carriers and 9000409 with 55. Each has 256 terminal residents.
The controller has up to eight internal states. Exact means agreement
with the [six-state behavior](../../theory/README.md) on every allowed
cue and feedback history from birth, including the intervening blanks.
It can still guess wrong. Times below count ticks after the 65,536-tick
warmup. The branch preserved each ongoing life.

## The five blanks that mattered

In pool **9000409**, birth 25181 at tick 12313 changed the destination
on a blank in state 7 from state 3 to state 7. The first of five blanks
put this cell in state 7 at 12318. On the next four blanks the new transition
held it there. At 12323 it declined bad negative food. A copy starting
from its parent's table had made the same decisions up to that point
but would now have gathered. Rest cost 1 instead of 10, saving **9
energy** immediately. The next positive meal gave the cell 6. This
occurred before the birth at 12511 of its child on the surviving path.
It had four children and was displaced at 12644.

No physically possible sequence made only of one- and two-tick gaps
can distinguish these two tables by their actions. Four is the
shortest *training* length that can. On matching voluntary test lives
the edit had zero effect at lengths 1 and 2. At length 4 it added
**28.84 percentage points** of correct first returns and 46.22 net
energy [43.51, 48.95]. At length 5 it added 29.06 points and 45.34
energy [42.58, 47.98]. The cell still fell short of the full tracking
rule at that time. The actual comparison covers one decision. It cannot establish
that the edit caused any additional births.

Pool **9000263** reached a similar transition at tick 147508. Birth
285291 changed the blank destination in state 6 from 4 to 6. Two
blanks can expose the difference. It added 0.48 energy [0.08, 0.88]
in two-blank tests and 1.45 [0.93, 1.97] with four blanks. Here the
first carrier never exercised its new transition. It lived 64 ticks
and produced one child.

All 55 and 13 final exact residents respectively descend from these
two individuals and retain the corresponding blank self-transition.
Other edits temporarily disrupted the behavior. In 9000409 a later
edit at 141685 stopped gathering on blanks in state 5. In 9000263 a
later transition at 237834 restored handling of repeated blanks, but
all four mean energy differences were slightly negative with intervals
spanning zero. Its carrier did benefit by 7 at its first differing
decision at 238313. A useful decision need not imply a positive
average effect on the separate schedules.

## Completing, losing and recovering the exact policy

- In 9000263 the first exact birth occurred at 205445. All 13 terminal
  carriers instead trace to an entry at 250074, when bit 145 changed
  the transition after a harmful positive meal in state 6 from 3 to 1.
  The line had never previously been exact even on isolated blanks.
- In 9000409 a one-blank solution appeared on the surviving path by
  2355 and was subsequently lost. The first full birth anywhere in
  the pool was at 15562. The path to all 55 terminal carriers first
  reached full behavior at 22681, lost it and recovered it at 177199.
  It lost it again at 220221 when bit 56 sent a harmful positive meal
  in state 1 to state 6 instead of 2. Two branches restored the
  destination to 2 at 254246 and 260755, contributing 50 and five
  terminal carriers. They share the earlier loss and its ancestry.

The final changes preserved the immediate preference for negative food
but altered later choices. Each improved performance even with isolated
blanks, adding 1.96 net energy [1.31, 2.71] in 9000263 and 0.85
[0.42, 1.33] in each of the two branches of 9000409. The two absolute
first entrants also benefited in isolated-blank tests.

Neither pool's first exact birth nor any of the three births founding
the final continuous branches used its new transition in its own life.
Across all 36 and 216 entries respectively, five and 40 first carriers
used the edited edge. Only five and 29 made a different choice before
removal or cutoff. An entry counts a new exact child from a non-exact
parent. Just 35 and 16 of these entries were new on their own path.
They cannot be counted as independent origins.

## How descendants used the edit

For each exact descendant on the sampled terminal paths, restore just
its branch's entry bit in a copy from birth. Leave other edits in
place. Compare the first differing decision on the actual food history.
Retain all branches, including copies that never act, and omit the entry
individuals themselves from these counts.

Of 111 direct descendants in 9000263, 28 made such a decision. It
helped 25 and hurt three. The earliest cost 7 at tick 250172. The
first benefit was 7 at 250442. In 9000409, 105 of 685 made a different
decision, with 98 benefits and seven losses. The comparison favored the
intact cell before or at the birth of a continuing child in 13 and 54
cases respectively.

All 133 first divergences remained when both controllers received
only one blank per interruption, preserving signed encounters and the
actual paying sign at each. This also preserved all earlier signed
choices. Compression changes costs and time. It shows repeated blanks
were unnecessary for those particular contrasts. The earlier edits
above separately explain how a controller could handle repeated blanks.
The additional unmutated descendant sample overlaps these ancestry
counts. Neither sample estimates unselected efficacy.

## Checks and reproducibility

The main and instrumented descendant replays match all 12 warmup and
active ledger lines byte for byte, including terminal histograms and
sampled ranks. The original ledger does not record parentage. IDs here
are deterministic reconstructions, starting with branch slot plus one,
then all births in proposal order. The observer never alters the
simulator's random streams or feeds hidden information to a cell.

The physical comparisons use 128 tapes per pool, each with 64 voluntary
signed offers, both initial signs and both hidden rules. Cues, gap
positions and changes are shared across lengths and alternatives.
Repeated blanks are individually charged. Each copy starts with energy
64, without division or replacement. Death retains the lethal cost
and all future scheduled returns count as misses. Intervals are
pointwise 95% percentiles over 4,096 resamples of whole tapes. They
describe uncertainty over schedules for specific selected edits.
No held-out lengths enter these comparisons.

From the repository root with Python 3.10+ and g++ supporting C++17,
use the following. Both commands run serially. The second regenerates
and compares every evidence file. Its optional `--write` replaces
this folder's nine evidence files.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.length.descent
python3 -BS -m unittest "$m.test_descent"
python3 -BS -m "$m.run"
```

[Results](results.json) include post-placement residence episodes,
with exclusive ends and an open final interval. [Entries](entries.tsv)
records the first carriers of every uninterrupted exact branch.
[Terminal](terminal.tsv) identifies exact residents.
[Descent](descent.tsv) follows the union of the focal lineages with
clonal links collapsed. [Descendants](descendants.tsv) preserves both
overlapping follow-up samples. [Precursors](precursors.tsv) and
[decisions](ticks.tsv) give the earlier carriers and every actual tick
of the focal cases. Energy there is measured before payment. The
parent choice stops at the first divergence. [Entry tests](utility.tsv)
and [earlier tests](earlier.tsv) give the voluntary comparisons.

In witness strings A and B are successful negative and positive meals,
a and b harmful meals, − and + signed rests, and a dot a blank. A
question mark precedes the differing cue. The general observer allows
arbitrary feasible feedback. The physical witnesses additionally hold
the paying sign fixed between interruptions. The bound is the smallest
maximum training length admitting a difference. State and edit indices
start at zero.
