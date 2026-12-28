# One remembered balance can change a birth hundreds of decisions later

[Roadmap D2 and D5](../../../../../../../ROADMAP.md#start-here) ·
[Protocol](PLAN.md) · [Counts](summary.json) · [Parent decisions](parents.csv)

A digital individual rested at choice 305 and had a child. In a
private copy of its controller, changing **one reading at update nine**
from 84 to the preceding value of 78 left every action through choice
304 unchanged. After 295 intervening updates it gathered instead.
On a one-tick copy of the real physical situation it missed the
birth. The other two families still reproduced.

An independent [case study](witness/README.md) recovered the source of
the effect. For 207 consecutive updates the fifth memory row looked
identical in both versions. Row four still held the difference. It
later reversed the fifth row's vote for rest. The [ancestral
analysis](assembly/README.md) separates earlier changes to the actions
from preservation of the old signal.

The [longest parentage effect](contrast/README.md) went the other way.
When one earlier 15-unit parent payment went unnoticed in the private
reading, a simulated actor would have had an additional opportunity
to reproduce 371 common updates later. In the actual history it
gathered instead. Information about past costs can change **who has
a child now** in either direction.

## How often it happened

Use one stale private reading per probe. Preserve physical energy,
the clock, every other actor and every later input until the first
different action. Compare strict winners only in this table. Count
distinct decisions, so several readings changing the same decision
count once. Delay groups are nested.

| Population | Minimum common updates | Decisions changed | Parent only on actual path | Parent only on copy | Alive only on actual path | Alive only on copy |
|---|---:|---:|---:|---:|---:|---:|
| Surviving archive | 6 | 1,097 | 14 | 10 | 11 | 3 |
| Surviving archive | 12 | 980 | 12 | 10 | 8 | 2 |
| Surviving archive | 24 | 790 | 9 | 8 | 6 | 2 |
| Surviving archive | 83 | 341 | 5 | 5 | 3 | 0 |
| Other 16 archives | 6 | 644 | 2 | 1 | 1 | 6 |
| Other 16 archives | 12 | 452 | 2 | 0 | 0 | 6 |
| Other 16 archives | 24 | 351 | 1 | 0 | 0 | 2 |
| Other 16 archives | 83 | 122 | 0 | 0 | 0 | 0 |

All six-update parentage existence predictions passed, including
the other archives. At 24 updates the focal population still had
nine actual-only parent decisions. Only one of the fourteen
actual-only and one of the ten copy-only cases at six updates
transferred strictly both ways with just the fifth row's rest vote.
The other cases need a different explanation. In the focal population,
28 probes led to the fourteen actual-only decisions in fourteen actors,
and 15 probes to ten copy-only decisions in eight actors.

The broader census included 1,650,348 eligible edits with subsequent
choices in the surviving archive. Of those, 161,395 converged to the
factual state, 63,729 ended while still unresolved and 1,425,224 changed
a winner, including 469 involving a tie. Another 116 eligible pairs
of readings ended without another decision. The 2,160 strict probes
with six common updates reached just 679 actors. Long-delayed effects
were rare. None of the copies continued beyond the changed decision.

## Earlier payments and inheritance

The [payment check](DEBIT.md) initially assumed every parent lost
exactly 15 units on that tick. This failed. A [separate charge](UPKEEP.md)
could add one. Independent observations of both parent slots verified
84,153 eligible payment readings without upkeep and 2,540 with upkeep.
Only the former isolate the birth debit. Of those 84,153 edits, 68,552
changed a winner. Just 241 changed it strictly after six or more
common updates, across 193 distinct decisions.

Removing the selected 371-update example's entire life still left
**52 distinct decisions in 47 other actors** after at least 83 common
updates. At six or more, two decisions made the actor a parent only
on the actual path and one only on the copy. Neither direction recurred
at 83 in this reduced set. Both [follow-up predictions](debit.json)
passed. A private balance can reflect the cost of parenthood without
identifying the event or the child.

Four of the fourteen actual children had descendants at the horizon.
Each was an ancestor of all 487 endpoint individuals. **None** of the
fourteen donations from the affected parents through those births
reached that horizon. Six of them did travel onward, one for ten more
generations. See the [physical descent check](propagation/README.md)
and [endpoint accounting](descent.json). Numerical child identities
can be reused in alternative worlds. Only factual parent-child edges
enter these calculations.

This is evidence that prior experience can change immediate reproduction
in an evolved controller. The observations cannot tell us whether the
population would have done better without those particular readings,
whether the controller learned a new rule or whether natural selection
favored the long delay. The histories are from the recurrent archived
CPU controller. The GPU comparisons test a different, bounded controller.

## Independent reproduction

Use the repository root and the pinned historical sources. Keep all
large observations in private scratch space outside the checkout.
The first command recovers the original timing ledger. Two observer
builds must agree on every frame, donation, parent and changed action.
The settlement check counts actual parent events, including cases with
a different family in the same child slot.

```sh
work=$(mktemp -d)
mkdir "$work/clock" "$work/stale" "$work/fees"
p=examples.research.duet.autopilot.lifetime.retention
python3 -BS -m "$p.activation.native" --work "$work/clock"
m="$p.parentage"
python3 -BS -m "$m.native" --work "$work/stale"
python3 -BS -m "$m.measure" --work "$work/stale" --births "$work/clock/births"
python3 -BS -m "$m.fees" --work "$work/fees"
python3 -BS -m "$m.debit" --work "$work/stale" --births "$work/clock/births" --fees "$work/fees"
python3 -BS -m "$m.propagation.run" --births "$work/clock/births"
python3 -BS -m unittest "$m.test_parentage" "$m.test_descent" "$m.propagation.test_chains"
```
