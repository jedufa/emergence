# Six transmitted copies, nineteen combinations

**At the end of one selected world, 487 living members carried copies
from just six of the 1,024 controller strands present when mutation was
frozen.** The six originated in six different individuals. Their
descendants carried 19 distinct sequence pairs. Eighteen pairs had
four-reading motor responses absent from that world's entry population.
Those 18 accounted for 380 of 487 endpoint members.

The [pedigree](../ancestry/README.md) connects individuals to **all**
their ancestors. Here we label the two actual controller copies at
tick 57,600, then follow the specific side passed by each parent in
every birth until death of the population or tick 72,000. The separate
native policy and unused size counters are outside this comparison.
Copies can be identical in sequence while having different donors.

## The full survivor, 2937091394

| Cohort | Members | Distinct entry copies represented | Sequences | Unordered pairs | Motor patterns | Members with a pattern absent at entry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entry | 512 | 1,024 | 582 | 484 | 443 | 0 |
| All births under freeze | 43,746 | 372 | 285 | 780 | 678 | 38,093 |
| Endpoint | 487 | 6 | 6 | 19 | 19 | 380 |

No original entrant remained alive at the endpoint. The 43,746 births
contained 696 distinct pairings absent at entry and 557 distinct motor
patterns absent at entry. Pairing existing strands can change a
controller's response while every transmitted strand remains unchanged.
We have only one full survivor, selected in advance for [restart
coverage](../durable/PLAN.md). Repeated births are related.

## Fifteen other entrants and an early loss

In all 15 other populations that entered and later died, at least
one newborn had a response absent at entry. Of 5,092 births, 1,678
had a pair absent at entry and 459 had a response absent at entry.
At their last living ticks, two of 15 remaining individuals had such
a response. The early loss never entered. This contrast alone rules
out treating the appearance of a new pattern as sufficient for survival.

The [first recorded case](data/results.json) was child 163807 of
163119 and 163632 in world 2936007318, receiving the first copy from
each parent. The [world table](data/worlds.csv) gives every denominator.
An entry comparison cannot exclude an earlier historical occurrence.

## What is a motor pattern?

On a disposable copy with zero private state, feed each four-value
sequence made from 12 and 84. After the fourth update record the six
non-rest score differences against rest. Require all 96 integers to
match for an equal pattern. The [native observer](donor.hpp) and an
[independent dense calculation](analysis.py) agreed. Two CPU builds
also agreed on every actual transmission, the archived frames and
all parent events. This panel probes the private score contribution.
A different score can still yield the same action. It establishes no
fitness benefit, learning or cumulative improvement.

## Reproduction

The [plan](PLAN.md) fixes the cohort, measurement and first example.
In each compact receipt, an entry is a UID and two strings. Each
string starts with s and each digit stores one physical value plus
three. In birth order, a donor number is twice the parent UID plus
its selected side. The first child's ID and final living IDs are
explicit. Lost worlds use the last nonempty cohort. For the pre-entry
loss there is no controller tracking and no attributed final member.
The receipts support a complete independent recount. Native replay
also checks the identity of the source transcripts.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.transmission.run
work=$(mktemp -d)
python3 -BS -m examples.research.duet.autopilot.lifetime.transmission.native --work "$work"
python3 -BS -m examples.research.duet.autopilot.lifetime.transmission.run --work "$work"
```
