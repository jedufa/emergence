# Six matches came from the same two entry slots

This exploratory follow-up to the [contact test](PLAN.md) tracks
physical copies under the recorded whole-strand rule. Each of the 512
entrants had two labelled slots at tick 57,600. Equal sequences in
different slots retain separate labels through every donation.

Of the **322 compatible slot pairs** from distinct entrants, involving
53 slots in total, **only two** could have met through the actual parents
of a frozen birth. Across all 43,746 births, the parents offered 1,373
distinct combinations of slots from different entrants. The two
compatible combinations among them accounted for 23 labelled choices
across 14 encounters. All six recorded matches inherited the same one
of those two combinations.

At tick 72,000 the 487 living individuals carried descendants of six
entry slots. Only one of the two slots behind the six matches was
still represented, with 127 copies in 84 individuals. This identifies
shared descent in one selected history. It cannot establish why either
copy persisted or disappeared.

The [checker](roots.py) expands the passing sequences to physical slots
using the [frozen transmission record](../../../../transmission/README.md).
It carries labels forward through the actual donations and checks the
six matches and every endpoint slot again by following donors backward.
It excludes combinations from a single entrant in both counts of
possible pairs. Hypothetical row exchange would mix labels within
strands and is outside this calculation.

From repository root, reuse the private work directory from the
[ancestral reconstruction](../README.md).

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access
python3 -BS -m unittest "$m.test_roots"
python3 -BS -m "$m.roots" --work "$work"
```
